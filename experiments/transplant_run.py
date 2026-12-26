"""J330–331 acquisition screen. Run fit under the GPU lease, then evaluate under the same lease backend."""
import argparse
from functools import partial
import json
from pathlib import Path

import jax

from experiments import plan_transplant as plan
from experiments import revision_eval, revision_fit, transplant_score


def config(arm):
    return dict(initializer=partial(plan.initialize, arm=arm),
                experiment_id=f"J330-{arm}", project_h0=True)


def fit(root):
    batch = revision_fit.training_batch()
    root.mkdir(exist_ok=False, parents=True)
    counts = {
        arm: {seed: transplant_score.precheck(plan.initialize(seed, arm), batch)
              for seed in revision_fit.FIT_SEEDS}
        for arm in plan.ARMS
    }
    (root / "initial.json").write_text(json.dumps(counts, indent=2))
    if any(n for values in counts.values() for n in values.values()):
        raise RuntimeError("Initial complete group, aborting before fitting")
    for arm in plan.ARMS:
        revision_fit.run_fit(root / arm, batch=batch, **config(arm))


def evaluate(root):
    paths = {}
    batch_hash = revision_fit.batch_hash(revision_fit.training_batch())
    for arm in plan.ARMS:
        fits = revision_fit.load_frozen(root / arm, expected_batch_hash=batch_hash, **config(arm))
        paths[arm] = root / f"live-{arm}"
        revision_eval.run_evaluation(fits, paths[arm], seeds=revision_fit.TRAIN_SEEDS,
                                     delay_pairs=revision_eval.SEEN_DELAY_PAIRS)
    result = transplant_score.score(paths, expected_seeds=revision_fit.TRAIN_SEEDS)
    (root / "acquisition.json").write_text(json.dumps(result, indent=2))
    return result["gate"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "evaluate"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    with jax.default_matmul_precision("highest"):
        if args.phase == "fit":
            fit(args.root)
        elif not evaluate(args.root):
            raise SystemExit(1)
