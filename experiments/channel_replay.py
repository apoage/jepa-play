"""Check static channel separation against both recorded behaviors."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from experiments import (channel_move, evidence_history, feedback_batch, input_fit,
                         input_probe, legacy_parity, live_stream, reverse_fit, stream_cases, stream_replay)


def encode(obs, previous, arm):
    return channel_move.guard(feedback_batch.encode(obs, previous, arm))


def guarded_episode(*args, **kwargs):
    return live_stream.episode(*args, **kwargs, encode_fn=encode)


def run(fit, archive, probe, out, baseline_trace):
    out.mkdir(exist_ok=False, parents=True)
    originals = reverse_fit.load_all(fit)
    reference = json.loads((probe / "scores.json").read_text())
    moved, report = {}, {}
    for name, base in originals.items():
        with np.load(probe / f"{name}.npz", allow_pickle=False) as saved:
            tuned = {k: jax.device_put(saved[k]) for k in saved.files}
        moved[name] = channel_move.relocate(base, tuned)
        report[name] = {}
        for split in ("train", "unseen_order", "unseen_price"):
            rows = evidence_history.cases(split)
            x = np.asarray(input_probe.inputs(rows))
            old = reference[split][name]["tuned"]
            baseline = np.asarray(input_fit.logits(tuned, x))
            if not np.array_equal(baseline, old["logits"]):
                raise ValueError("J519 saved logits failed to reproduce")
            y = np.asarray(input_fit.logits(moved[name], channel_move.move_frames(x)))
            if y.shape != (len(rows), 7) or not np.isfinite(y).all():
                raise ValueError("Invalid probe output")
            same = y.argmax(1) == np.asarray(old["actions"])
            if not same.all():
                raise ValueError(f"Changed probe actions for {name} on {split}")
            report[name][split] = dict(matched=int(same.sum()), n=len(rows),
                                       max_drift=float(np.abs(baseline-y).max()),
                                       logits=y.tolist())
    (out / "probe.json").write_text(json.dumps(report, allow_nan=False))
    cases = stream_cases.select(archive)
    if len(cases) != 720:
        raise ValueError("Incomplete legacy sample")
    result = stream_replay.replay(moved, cases, out / "legacy", episode=guarded_episode)
    legacy_parity.compare(baseline_trace, out / "legacy" / "trace.jsonl")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "archive", "probe", "out", "baseline_trace"):
        parser.add_argument("--" + key, type=Path, required=True)
    with jax.default_matmul_precision("highest"):
        print(run(**vars(parser.parse_args())))
