"""The same checkpoint as FP32 and as 8-bit on `dev`: answer flips and score change per cell.

    .venv/bin/python -m experiments.quantized_drift --corpus D --checkpoint CKPT.npz [--out EXPORT.npz]
        [--fp32 step head] [--strict]

The tolerance, written here before the first run: a cell passes when fewer than 2 percent of its answers flip
between the FP32 and the 8-bit model and top-1 does not drop by more than 1 point. This is a diagnostic on
`dev`; it decides nothing about any eval_* split and it is not a gate.

Choice and cosine are taken in the space the core was trained in: the scaled, centred targets, mean 0. An existing
--out is reused only if it was made from this checkpoint file with the same --fp32; otherwise it is refused.

Cells: M5's battery (experiments/battery.py) owns the cells once it lands. Its hook below is written blind and
must be checked when M5 arrives. Until then the cells are the corpus fields of SPEC-corpus v0: the level, the
label_kind, and the wording form.
"""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import train_core_scale
from jepa_play import core_scale, quantize
from jepa_play.solved import choose

FLIP_TOLERANCE = 0.02  # written before the first run: a cell passes under 2 percent flipped answers
SCORE_TOLERANCE = 0.01  # and top-1 does not drop by more than 1 point
CHUNK = 512


def dev_candidates(data):
    """The answers `dev` uses, as the core was trained to give them: (vectors [m, dim], ids [m]).

    The vectors are targets[ids] of the fit's scaling (training mean subtracted, one factor), so the mean to
    subtract from them and from the core's outputs is 0. An answer that train never names has no row in targets
    and gets the same transform. The candidate set of a dev scoring can only hold answers dev itself names."""
    dev = data["splits"]["dev"]
    ids, first = np.unique(dev["answer_id"], return_index=True)
    targets, mean, scale, known = train_core_scale.answer_targets(data)
    unseen = ((dev["answer_vec"][first] - mean) * scale).astype(np.float32)
    return np.where(known[ids][:, None], targets[ids], unseen), ids


def cells_of(dev):
    """The rows of one cell. The battery hook above is tried first; the corpus fields decide until M5 lands."""
    try:
        from experiments import battery

        return battery.cells_for_corpus(dev)
    except (ImportError, AttributeError):
        cells = {"all": np.arange(len(dev["tokens"]))}
        for field in ("level", "label_kind", "form_id"):
            for value in np.unique(dev[field]):
                cells[f"{field} {value}"] = np.flatnonzero(dev[field] == value)
        return cells


def run_model(config, params, dev, chunk=CHUNK):
    """(states, answers) of the whole split, no dropout."""
    model = core_scale.with_parameters(config, params)
    return core_scale.run(model, dev["tokens"], dev["input_vec"], dev["input_kind"], config.thinking, chunk)


def drift_report(config, fp_answers, q_answers, dev, candidates, candidate_ids):
    """Answer flips and score change per cell, with the verdict the tolerances give."""
    def choice(answers):
        if config.arm == "classes":
            return np.asarray(answers).argmax(1)  # the answer number itself
        return choose(np.asarray(answers), candidates, 0.0)  # the place in the candidate list

    fp_choice, q_choice = choice(fp_answers), choice(q_answers)
    right = dev["answer_id"] if config.arm == "classes" else \
        np.array([{int(a): i for i, a in enumerate(candidate_ids)}[int(a)] for a in dev["answer_id"]])
    flips = fp_choice != q_choice

    cosine = None
    if config.arm != "classes":
        def unit(x):
            x = np.asarray(x, float)
            return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)

        own = candidates[right]
        cosine = ((unit(fp_answers) * unit(own)).sum(1), (unit(q_answers) * unit(own)).sum(1))

    rows = []
    for name, rows_of in cells_of(dev).items():
        row = {
            "cell": name, "rows": int(len(rows_of)), "flips": int(flips[rows_of].sum()),
            "flip_share": float(flips[rows_of].mean()),
            "top1_fp32": float((fp_choice[rows_of] == right[rows_of]).mean()),
            "top1_int8": float((q_choice[rows_of] == right[rows_of]).mean()),
        }
        row["top1_change"] = row["top1_int8"] - row["top1_fp32"]
        if cosine is not None:
            row["cosine_fp32"], row["cosine_int8"] = float(cosine[0][rows_of].mean()), float(cosine[1][rows_of].mean())
            row["cosine_change"] = row["cosine_int8"] - row["cosine_fp32"]
        row["verdict"] = "PASS" if row["flip_share"] < FLIP_TOLERANCE and row["top1_change"] >= -SCORE_TOLERANCE else "DRIFT"
        rows.append(row)
    return rows


def main(args):
    params, config = quantize.load_training_checkpoint(args.checkpoint)
    data = train_core_scale.load_corpus(args.corpus, config.vocab, splits=("train", "dev"))  # the model's own table
    dev = data["splits"]["dev"]
    if args.out is None:
        args.out = quantize.default_export_path(args.checkpoint)
    facts = quantize.export_facts(args.checkpoint, args.fp32)
    if Path(args.out).exists():
        manifest = json.loads(Path(args.out).with_suffix(".json").read_text())
        for key, want in facts.items():
            if manifest.get(key) != want:
                raise ValueError(f"{args.out} exists and was made with {key} {manifest.get(key)!r}, this request has "
                                 f"{want!r}: pass another --out")
    else:
        entries = quantize.quantize_leaves(params, keep_fp32=tuple(args.fp32))
        quantize.save_export(args.out, entries, config=config, extra=facts)
        print(f"export {args.out}: {quantize.byte_report(entries)['bytes']:,} bytes", flush=True)
    int8_params = quantize.load_export(args.out, config)

    fp_states, fp_answers = run_model(config, params, dev)
    q_states, q_answers = run_model(config, int8_params, dev)
    print(f"states: fp32 mean std {fp_states.std(0).mean():.3f}, int8 {q_states.std(0).mean():.3f}", flush=True)

    candidates, candidate_ids = dev_candidates(data)
    rows = drift_report(config, fp_answers, q_answers, dev, candidates, candidate_ids)
    report = {
        "checkpoint": str(args.checkpoint), "export": str(args.out), "keep_fp32": args.fp32,
        "tolerances": {"flip_share": FLIP_TOLERANCE, "top1_drop": SCORE_TOLERANCE},
        "config": asdict(config), "cells": rows,
        "drift": any(row["verdict"] == "DRIFT" for row in rows),
    }
    out = Path(args.out).with_suffix(".drift.json")
    out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    for row in rows:
        cosine = f", cosine {row['cosine_fp32']:.3f} -> {row['cosine_int8']:.3f}" if "cosine_fp32" in row else ""
        print(f"{row['cell']}: {row['rows']} rows, flips {row['flips']} ({100 * row['flip_share']:.2f} %), "
              f"top1 {100 * row['top1_fp32']:.1f} -> {100 * row['top1_int8']:.1f}{cosine}  {row['verdict']}")
    print(f"report in {out}: {'DRIFT' if report['drift'] else 'all cells pass'}")
    if args.strict and report["drift"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--checkpoint", required=True, help="ckpt_<step>.npz of train_core_scale")
    parser.add_argument("--out", help="the 8-bit export to write or reuse, default <checkpoint dir>-export/")
    parser.add_argument("--fp32", nargs="*", default=[], help="tensors kept FP32 in the export, e.g. step head")
    parser.add_argument("--strict", action="store_true", help="exit 1 when a cell drifts")
    a = parser.parse_args()
    main(a)
