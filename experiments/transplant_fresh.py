"""J330 held-out evaluation of the same acquisition-screened checkpoints."""
import argparse
import json
from pathlib import Path

import jax

from experiments import revision_eval, revision_fit, transplant_run, transplant_score, update_audit
from jepa_play import read_action


def run(root):
    paths = {arm: root / f"live-{arm}" for arm in transplant_score.ARMS}
    acquisition = transplant_score.score(paths, expected_seeds=revision_fit.TRAIN_SEEDS)
    if not acquisition["gate"] or acquisition != json.loads((root / "acquisition.json").read_text()):
        raise RuntimeError("Acquisition gate failed or evidence changed")
    batch_hash = revision_fit.batch_hash(revision_fit.training_batch())
    models = {}
    for arm, path in paths.items():
        fits = revision_fit.load_frozen(root / arm, expected_batch_hash=batch_hash,
                                        **transplant_run.config(arm))
        before = json.loads((path / "summary.json").read_text())["fingerprints"]["before"]
        if before != {str(k): read_action.param_fingerprint(p) for k, p in fits.items()}:
            raise RuntimeError("Checkpoint changed after acquisition")
        models[arm] = fits

    dest = root / "fresh"
    dest.mkdir(exist_ok=False)
    seeds = tuple(range(330100, 330132))
    live = {arm: dest / arm for arm in models}
    for arm, fits in models.items():
        revision_eval.run_evaluation(fits, live[arm], seeds=seeds,
                                     delay_pairs=revision_eval.ALL_DELAY_PAIRS)
    result = transplant_score.score(live, expected_seeds=seeds, fresh=True)
    (dest / "live.json").write_text(json.dumps(result, indent=2))
    supplied = update_audit.run_audit(models["transfer"], dest / "supplied",
                                      train_seeds=revision_fit.TRAIN_SEEDS,
                                      fresh_seeds=tuple(range(330200, 330232)))
    return result["gate"] and supplied["gates"]["exact_sequence_pass"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    with jax.default_matmul_precision("highest"):
        if not run(parser.parse_args().root):
            raise SystemExit(1)
