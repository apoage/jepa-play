"""M1: train the scaled core on a corpus of SPEC-corpus v0, with checkpoints, resume and mixed precision.

    .venv/bin/python -m experiments.train_core_scale --corpus D --preset s16m --loss infonce [--precision fp32]
        --goal-rule TEXT [--steps N] [--hours H] [--ckpt-dir D] [--ckpt-minutes M] [--seed S] [--batch B]

Rules of the run, fixed before any fit:

- Only `train` is read for training, and the fingerprint hashes only meta.json, vocab.json, answers.json and
  train.npz. No `eval_*` split is ever opened, not even to hash it. `dev` belongs to the drift script.
- The loss is one of mse, sigreg, infonce (the teacher's answer vectors) or classes, the control without any
  teacher. Which one ran, and what the host supplied, is written into config.json.
- BF16 mixed precision by default: the core's matrix products compute in BF16; the losses (with the InfoNCE and
  SIGReg products), master weights and optimizer state stay FP32. --precision fp32 is the reference.
- Scoring: the last checkpoint at `steps_planned` is scored, never one chosen by looking at any split. A run that
  --hours or a signal stopped is unfinished (config.json: "finished": false) and is resumed, not scored.
- A checkpoint every --ckpt-minutes holds parameters, optimizer state and the step number. A restarted run
  resumes from the newest one and continues exactly, because step i always draws the same random numbers.
  A checkpoint is written whole or not at all (temporary name, then rename); an unreadable newest file is
  skipped with a warning; only the newest --keep-ckpts stay; SIGTERM or SIGINT saves and leaves after the
  current compiled chunk.
- A resume must have the same config, seed, batch and data fingerprint, or it is refused. --fresh refuses a
  directory that holds checkpoints: nothing is overwritten or moved, give it another directory.
- The goal rule is required and recorded, not chosen here: M5 owns the scoring.
"""
import argparse
import hashlib
import io
import json
import os
import re
import signal
import sys
import time
import zipfile
from dataclasses import asdict, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jepa_play import core_scale
from jepa_play.core import scaled_targets

SPLITS = ("train",)  # what a fit reads; everything else, above all eval_*, is off limits there
CHECKPOINT_NAME = re.compile(r"ckpt_\d+\.npz")  # nothing else in the directory is a checkpoint
SCORING_RULE = "the last checkpoint at steps_planned is scored"


def fingerprint_files(splits):
    return ("meta.json", "vocab.json", "answers.json") + tuple(f"{s}.npz" for s in splits)


def sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_corpus(directory, slots, splits=SPLITS):
    """The corpus of SPEC-corpus v0. Only the named splits are read; an eval_* split is refused even when named.

    Every file is read once: its hash, the fingerprint, is of the very bytes that are parsed."""
    directory = Path(directory)
    for name in splits:
        if name.startswith("eval_"):
            raise ValueError(f"split {name} is not allowed here")
    raw = {name: (directory / name).read_bytes() for name in fingerprint_files(splits)}
    meta, vocab, answers = (json.loads(raw[name]) for name in ("meta.json", "vocab.json", "answers.json"))
    if len(vocab) > slots:
        raise ValueError(f"{len(vocab)} vocab entries do not fit in {slots} slots: raise --slots or shrink the corpus")
    splits_data = {}
    for name in splits:
        with np.load(io.BytesIO(raw[f"{name}.npz"])) as file:
            arrays = {key: file[key] for key in file.files}
        n = len(arrays["tokens"])
        for key in ("answer_id", "answer_vec", "input_kind", "input_vec", "level", "form_id", "objects", "label_kind", "group"):
            if key not in arrays:
                raise ValueError(f"split {name} has no {key}")
            if len(arrays[key]) != n:
                raise ValueError(f"split {name}: {key} has {len(arrays[key])} rows, tokens has {n}")
        if arrays["answer_vec"].shape[1] != meta["dim"]:
            raise ValueError(f"answer vectors are {arrays['answer_vec'].shape[1]} wide, meta says {meta['dim']}")
        if arrays["answer_id"].max() >= len(answers) or arrays["answer_id"].min() < 0:
            raise ValueError(f"answer_id of split {name} is outside answers.json")
        if not set(np.unique(arrays["input_kind"])) <= {0, 1} or not set(np.unique(arrays["label_kind"])) <= {0, 1, 2}:
            raise ValueError(f"input_kind or label_kind of split {name} is out of range")
        tokens = arrays["tokens"]
        if tokens.size and (tokens.min() < 0 or tokens.max() >= slots):
            raise ValueError(f"split {name}: a token id ({tokens.min()}..{tokens.max()}) is outside the {slots} slots")
        splits_data[name] = arrays
    hashes = {name: hashlib.sha256(content).hexdigest() for name, content in raw.items()}
    return {"meta": meta, "vocab": vocab, "answers": answers, "splits": splits_data, "fingerprint": hashes}


def fingerprint(directory, splits=SPLITS):
    """meta.json plus the file hashes of everything the run may touch. Never an eval_* split."""
    directory = Path(directory)
    return {name: sha256(directory / name) for name in fingerprint_files(splits)}


def answer_targets(data):
    """(targets [answers, dim] scaled, mean [dim], scale). One row per answer, the teacher is one function of the text.

    The scale is that of core.scaled_targets: mean training answer subtracted, one factor so that the average
    squared entry over the answers seen in training is 1. Always answering with the average then costs about 1.
    """
    train = data["splits"]["train"]
    ids, vectors = train["answer_id"], train["answer_vec"]
    known = np.zeros(len(data["answers"]), bool)
    known[np.unique(ids)] = True
    first = np.unique(ids, return_index=True)[1]  # the first row that carries each answer
    raw = np.zeros((len(data["answers"]), vectors.shape[1]), np.float32)
    raw[ids[first]] = vectors[first]
    mean = raw[known].mean(0)
    scaled, scale = scaled_targets(raw[known], mean)
    targets = np.zeros_like(raw)
    targets[known] = scaled
    return targets, mean, float(scale), known


def build_config(args, data):
    """Preset + corpus facts + the run's own choices. Frozen here, before any step."""
    config = core_scale.preset_config(args.preset) if args.preset else core_scale.Config(width=args.width, depth=args.depth)
    return replace(
        config, arm=args.loss, dim=data["meta"]["dim"], bf16=args.precision == "bf16", vocab=args.slots,
        outputs=len(data["answers"]) if args.loss == "classes" else data["meta"]["dim"],
        steps=args.steps or config.steps,
        **{name: value for name, value in (("rate", args.rate), ("weight_decay", args.weight_decay),
                                           ("thinking", args.thinking), ("dropout", args.dropout),
                                           ("temperature", args.temperature), ("sigreg_weight", args.sigreg_weight),
                                           ("heads", args.heads))
           if value is not None},
    )


def step_of(path):
    """The step in a checkpoint's name."""
    return int(Path(path).stem.split("_")[1])


def save_checkpoint(directory, step, params, opt, config, seed, batch, data_fingerprint, extra, keep=2):
    """ckpt_<step>.npz with every leaf, next to ckpt_<step>.json with the run's facts.

    Written whole or not at all: each file is written under a temporary name and renamed into place, the sidecar
    before the npz, so a stop anywhere in a write leaves the previous checkpoint as the newest, and a stop in the
    very first write leaves none rather than one that cannot be read. Only the newest `keep` stay (0 keeps all):
    a 64M checkpoint is 0.77 GB and the RO02 pool has about 46 GB above its floor (house rule 3.3).
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    p_leaves, _ = jax.tree_util.tree_flatten(params)
    o_leaves, _ = jax.tree_util.tree_flatten(opt)
    arrays = {f"p{i}": np.asarray(x, np.float32) for i, x in enumerate(p_leaves)}
    arrays.update({f"o{i}": np.asarray(x, np.float32) for i, x in enumerate(o_leaves)})
    final = directory / f"ckpt_{step:08d}.npz"
    meta = {"step": int(step), "seed": int(seed), "config": asdict(config), "batch": int(batch),
            "fingerprint": data_fingerprint, **extra,
            "shapes": {"params": [list(x.shape) for x in p_leaves], "opt": [list(x.shape) for x in o_leaves]}}
    temporary = final.with_name(final.name + ".tmp")
    with open(temporary, "wb") as file:  # a file object: numpy appends no extension of its own
        np.savez(file, **arrays)
    meta_final = final.with_suffix(".json")
    meta_final.with_name(meta_final.name + ".tmp").write_text(json.dumps(meta, indent=1, sort_keys=True))
    os.replace(meta_final.with_name(meta_final.name + ".tmp"), meta_final)
    os.replace(temporary, final)  # last: the npz makes it a checkpoint, and its sidecar is already there
    if keep:
        for old in newest_checkpoints(directory)[keep:]:
            old.unlink()
            old.with_suffix(".json").unlink(missing_ok=True)
    return final


def newest_checkpoints(directory):
    """The whole checkpoints of the directory, newest first, by the step in the name."""
    found = [p for p in Path(directory).glob("ckpt_*.npz") if CHECKPOINT_NAME.fullmatch(p.name)]
    return sorted(found, key=step_of, reverse=True)


def newest_checkpoint(directory):
    """The newest checkpoint of the directory, by the step in its name, or None."""
    found = newest_checkpoints(directory)
    return found[0] if found else None


class CheckpointMismatch(Exception):
    """A checkpoint of another config, seed, batch or data: not skipped, never trained on."""


def load_checkpoint(directory, config, seed, batch, data_fingerprint):
    """(params, opt, step, meta) of the newest readable checkpoint. Shapes must be those of the config.

    A file that cannot be read whole (a stop landed in a write before the rename existed, or a bad copy) is
    skipped with a warning and the next older one is taken. A checkpoint of another config, seed, batch or data
    fingerprint is an error, and so is one that does not record its batch and fingerprint.
    """
    for path in newest_checkpoints(directory):
        try:
            meta = json.loads(path.with_suffix(".json").read_text())
            if meta["config"] != asdict(config) or meta["seed"] != seed:
                raise CheckpointMismatch(f"{path} was written by another config or seed")
            if meta.get("batch") != batch:
                raise CheckpointMismatch(f"{path} was written with batch {meta.get('batch')}, this run has batch {batch}: "
                                         "the data order would change")
            if meta.get("fingerprint") != data_fingerprint:
                saved = meta.get("fingerprint") or {}
                changed = sorted(n for n in {*saved, *data_fingerprint} if saved.get(n) != data_fingerprint.get(n))
                raise CheckpointMismatch(f"{path} was trained on other data: the fingerprint differs in {', '.join(changed)}")
            fresh_params, fresh_opt = core_scale.start(config, jax.random.key(seed))
            p_fresh, p_tree = jax.tree_util.tree_flatten(fresh_params)
            o_fresh, o_tree = jax.tree_util.tree_flatten(fresh_opt)
            with np.load(path) as file:
                p_leaves = [jnp.asarray(file[f"p{i}"]) for i in range(len(p_fresh))]
                o_leaves = [jnp.asarray(file[f"o{i}"]) for i in range(len(o_fresh))]
            for got, want, what in ((p_leaves, p_fresh, "params"), (o_leaves, o_fresh, "opt")):
                for x, y in zip(got, want):
                    if x.shape != y.shape:
                        raise CheckpointMismatch(f"{path}: a {what} leaf has shape {x.shape}, the config wants {y.shape}")
            return (jax.tree_util.tree_unflatten(p_tree, p_leaves), jax.tree_util.tree_unflatten(o_tree, o_leaves),
                    meta["step"], meta)
        except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile) as error:
            print(f"warning: {path} cannot be read whole ({type(error).__name__}: {error}); trying the next older one",
                  flush=True)
    raise FileNotFoundError(f"no readable checkpoint in {directory}")


def train(args):
    """One fit. Nothing here looks at dev or eval: the drift script scores, this one trains."""
    if not (args.goal_rule or "").strip():
        raise ValueError("--goal-rule is empty: write the goal rule before the fit")
    if args.fresh and args.ckpt_dir and newest_checkpoint(args.ckpt_dir):
        raise ValueError(f"--fresh, but {args.ckpt_dir} holds checkpoints: give another --ckpt-dir (nothing was touched)")
    data = load_corpus(args.corpus, args.slots)
    train = data["splits"]["train"]
    config = build_config(args, data)
    if args.batch is None:
        args.batch = core_scale.SUGGESTED_BATCH.get(args.preset, 64)
    targets, _, scale, _ = answer_targets(data)
    key = jax.random.key(args.seed)
    params, opt = core_scale.start(config, key)
    device = {
        "tokens": jnp.asarray(train["tokens"], jnp.int32),
        "pictures": jnp.asarray(train["input_vec"], jnp.float32),
        "is_picture": jnp.asarray(train["input_kind"], bool),
        "answer_id": jnp.asarray(train["answer_id"], jnp.int32),
        "targets": jnp.asarray(targets, jnp.float32),
        "n": jnp.asarray([len(train["tokens"])], jnp.int32),
    }
    step, resumed_from, checkpoints = 0, None, []
    timed, steady_seconds, steady_steps, compiled = {}, {}, {}, {}
    if args.ckpt_dir and newest_checkpoint(args.ckpt_dir):
        params, opt, step, meta = load_checkpoint(args.ckpt_dir, config, args.seed, args.batch, data["fingerprint"])
        resumed_from = int(step)
        print(f"resumed from {newest_checkpoint(args.ckpt_dir)} at step {step}", flush=True)
    started, last_saved, last_ckpt = time.perf_counter(), -1, 0.0
    stop = {"why": None}

    def ask_stop(signum, frame):  # the runner's TERM, or the 07:20 stop of the slice: save after this chunk
        stop["why"] = signal.Signals(signum).name

    for name in ("SIGTERM", "SIGINT"):
        signal.signal(getattr(signal, name), ask_stop)

    while step < config.steps:
        n = min(args.chunk, config.steps - step)
        if n not in compiled:
            compiled[n] = jax.jit(lambda p, s, f, n=n: core_scale.train_part(p, s, device, key, f, config, n, args.batch))
        clock = time.perf_counter()
        params, opt, losses = compiled[n](params, opt, step)
        seconds = time.perf_counter() - clock
        first_of_size = n not in timed
        timed[n] = timed.get(n, 0.0) + seconds
        if not first_of_size:  # the first call of a size carries its compile; steady speed comes after
            steady_seconds[n] = steady_seconds.get(n, 0.0) + seconds
            steady_steps[n] = steady_steps.get(n, 0) + n
        if not np.isfinite(np.asarray(losses)).all():
            raise RuntimeError(f"NaN or infinity in the loss at step {step}")
        step += n
        mean_loss = float(np.asarray(losses).mean())
        speed = f", {steady_steps[n] / steady_seconds[n]:.1f} steps/s" if n in steady_steps else " (compiling)"
        print(f"step {step} loss {mean_loss:.4f} ({seconds:.1f}s{speed})", flush=True)
        if args.ckpt_dir and (time.perf_counter() - last_ckpt >= args.ckpt_minutes * 60 or step == config.steps):
            path = save_checkpoint(args.ckpt_dir, step, params, opt, config, args.seed, args.batch, data["fingerprint"],
                                   {"loss": mean_loss, "wall_seconds": time.perf_counter() - started}, getattr(args, "keep_ckpts", 2))
            checkpoints.append(path.name)
            last_saved, last_ckpt = step, time.perf_counter()
            write_summary(args, config, data, step, steady_seconds, steady_steps, started, checkpoints, scale, resumed_from)
        if stop["why"]:
            print(f"stopping at step {step} on {stop['why']}: saving before leaving", flush=True)
            break
        if args.hours and time.perf_counter() - started >= args.hours * 3600:
            print(f"stopping at step {step}: {args.hours} hours are over", flush=True)
            break
    if args.ckpt_dir and step != last_saved:  # a run stopped by --hours or by a signal still leaves its state behind
        path = save_checkpoint(args.ckpt_dir, step, params, opt, config, args.seed, args.batch, data["fingerprint"],
                               {"loss": None, "wall_seconds": time.perf_counter() - started}, getattr(args, "keep_ckpts", 2))
        checkpoints.append(path.name)
        write_summary(args, config, data, step, steady_seconds, steady_steps, started, checkpoints, scale, resumed_from)
    return summary_of(args, config, data, step, steady_seconds, steady_steps, started, checkpoints, scale, resumed_from)


def summary_of(args, config, data, step, steady_seconds, steady_steps, started, checkpoints, scale, resumed_from):
    """The facts of the run: seed, preset, loss, fingerprint, steps, steps per second and the goal rule."""
    return {
        "task": "M1", "seed": args.seed, "preset": args.preset, "loss": args.loss, "precision": args.precision,
        "goal_rule": args.goal_rule, "parameters": core_scale.param_count(config), "config": asdict(config),
        "data": {"corpus": str(args.corpus), "fingerprint": data["fingerprint"], "meta": data["meta"],
                 "train_rows": len(data["splits"]["train"]["tokens"]), "answers": len(data["answers"]),
                 "target_scale": scale, "splits_read": list(SPLITS), "eval_splits_opened": 0},
        "steps_done": int(step), "steps_planned": config.steps, "finished": int(step) >= config.steps,
        "scoring_rule": SCORING_RULE, "compute": {"core": args.precision, "losses": "fp32"},
        "steps_per_second": {str(n): steady_steps[n] / steady_seconds[n] for n in steady_steps if steady_seconds[n] > 0},
        "wall_seconds": time.perf_counter() - started, "resumed_from_step": resumed_from,
        "checkpoints": checkpoints, "device": jax.devices()[0].platform,
        "batch": args.batch, "chunk": args.chunk,
    }


def write_summary(args, config, data, step, steady_seconds, steady_steps, started, checkpoints, scale, resumed_from):
    """config.json next to the checkpoints, so a killed run still leaves its facts behind."""
    if not args.ckpt_dir:
        return
    summary = summary_of(args, config, data, step, steady_seconds, steady_steps, started, checkpoints, scale, resumed_from)
    (Path(args.ckpt_dir) / "config.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--preset", choices=[*core_scale.PRESETS, "none"], default="s16m")
    parser.add_argument("--loss", choices=core_scale.ARMS, required=True)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--hours", type=float)
    parser.add_argument("--ckpt-dir")
    parser.add_argument("--ckpt-minutes", type=float, default=15.0)
    parser.add_argument("--keep-ckpts", type=int, default=2, help="checkpoints to keep, newest by step; 0 keeps all")
    parser.add_argument("--chunk", type=int, default=200, help="training steps per compiled call")
    parser.add_argument("--slots", type=int, default=core_scale.SLOTS)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--heads", type=int)
    parser.add_argument("--rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--thinking", type=int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--sigreg-weight", type=float)
    parser.add_argument("--goal-rule", required=True, help="the goal rule, written before the fit")
    parser.add_argument("--fresh", action="store_true", help="start at step 0; refused when --ckpt-dir holds checkpoints")
    a = parser.parse_args()
    if a.preset == "none":
        a.preset = None
    train(a)
