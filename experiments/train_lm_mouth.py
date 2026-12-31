"""Train the language-model mouth on (prompt, latent, sentence) pairs of a frozen core.

    train --arm mouth --seed 0 --preset s5m [--steps N] [--set rate=1e-3 ...]
        one arm -> .data/lm_mouth/<arm>_seed<seed>/ with checkpoints, vocab and config json (CPU, under an hour)

Arms: `mouth` reads the latent and the prompt; `twin` is the same model on the same prompts and latents with the
sentence targets permuted within each level (seed 8000 + seed), so it can only learn the prompt or learn by
heart; `prompt_only` has no projector at all (soft_tokens = 0). Everything else is identical, so the three runs
differ only in what they may read.

Cross-entropy on the sentence tokens only; the latent enters through stop_gradient, so no gradient reaches the
core. Dev perplexity and dev exact match are logged every tenth of the run on `tune` rows. The run checkpoints
after every tenth and resumes from the newest state, so a killed run continues where it stopped. Config json
carries seed, preset, the data fingerprint, steps, steps per second and the goal rule, as M1 does.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import equinox as eqx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.lmouth_pairs import OUT, PROMPT_LENGTH, fingerprint
from jepa_play import lm_mouth

ARMS = ("mouth", "twin", "prompt_only")
LOG_PARTS = 10
DEV_EVAL_ROWS = 150  # of the dev rows, looked at during training; the final dev number uses all of them
GOAL_RULE = ("the mouth describes the latent, not the prompt: with the prompt of A and the latent of B it says "
             "B's sentence, clearly above the twin on the unseen combinations; the cells are in "
             "experiments/lmouth_honesty.py and were frozen before scoring")


def asdict(config):
    return {field: getattr(config, field) for field in config.__dataclass_fields__}


def twin_targets(pairs, targets, seed):
    """The twin's targets: sentence targets permuted within each level among the training rows."""
    group, level = pairs["group"], pairs["level"]
    train = np.flatnonzero(group == "train")
    rng = np.random.default_rng(seed + 8000)
    moved = targets.copy()
    for one_level in np.unique(level[train]):
        rows = train[level[train] == one_level]
        moved[rows] = targets[rng.permutation(rows)]
    return moved


def encode_all(pairs, config, vocabulary, arm, seed):
    """Token ids for every row, the dev row numbers, and two leakage checks. Raises on unknown sentence words."""
    prompts = lm_mouth.encode(pairs["texts"].astype(str), vocabulary, config.prompt_length)
    sentences = pairs["sentences"].astype(str)
    sentence_ids = np.stack([lm_mouth.encode_sentence(s, vocabulary, config.sentence_length) for s in sentences])
    answers_in, targets = sentence_ids[:, :-1].copy(), sentence_ids[:, 1:].copy()
    if arm == "twin":
        targets = twin_targets(pairs, targets, seed)
    for name in np.unique(pairs["group"]):
        rows = np.flatnonzero(pairs["group"] == name)
        if name == "train":
            continue  # held-out wordings may bring words the training prompts never had
        if (sentence_ids[rows] == lm_mouth.UNKNOWN).any():
            raise ValueError(f"a sentence of {name} has an unknown word: the sentence vocabulary leaked out of training")
    return {
        "train": {"prompts": prompts, "latents": pairs["latents"], "answers_in": answers_in, "targets": targets},
        "dev_rows": np.flatnonzero(pairs["group"] == "dev"),
    }


@eqx.filter_jit
def _token_losses(model, prompts, latents, answers_in, targets):
    import optax

    logits = lm_mouth.logits_of(model, prompts, latents, answers_in)
    return optax.softmax_cross_entropy_with_integer_labels(logits, targets)


def training_rows(data, pairs):
    """Only the train-group rows of the encoded arrays: all that an optimizer step may sample from."""
    keep = np.flatnonzero(pairs["group"] == "train")
    return {key: value[keep] for key, value in data["train"].items()}


def evaluate(model, config, train, rows, chunk=500):
    """(perplexity, exact match) on the given rows, greedy decoding, no dropout."""
    import jax.numpy as jnp

    prompts, latents = jnp.asarray(train["prompts"][rows]), jnp.asarray(train["latents"][rows], jnp.float32)
    answers_in, targets = jnp.asarray(train["answers_in"][rows]), jnp.asarray(train["targets"][rows])
    losses = []
    for begin in range(0, len(rows), chunk):
        part = slice(begin, begin + chunk)
        losses.append(np.asarray(_token_losses(model, prompts[part], latents[part], answers_in[part], targets[part])))
    losses = np.concatenate(losses)
    real = np.asarray(targets) != lm_mouth.PAD
    perplexity = float(np.exp(losses[real].mean()))
    ids, texts = lm_mouth.speak(model, prompts, latents, config)
    truth = [lm_mouth.decode(row) for row in np.asarray(targets)]
    return perplexity, float(np.mean([said == want for said, want in zip(texts, truth)]))


def newest_checkpoint(directory):
    """(path, step) of the single newest checkpoint slot, or (None, 0)."""
    meta_path = Path(directory) / "ckpt.json"
    if not meta_path.exists():
        return None, 0
    return meta_path.with_suffix(".eqx"), json.loads(meta_path.read_text())["step"]


def save_checkpoint(directory, params, state, step, seconds, config, arm, seed, sources):
    """One slot, written atomically: a killed run resumes from the newest state, old states are not kept."""
    import os

    import equinox as eqx

    directory.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(directory / "ckpt_new.eqx", {"params": params, "state": state})
    (directory / "ckpt_new.json").write_text(json.dumps(
        {"step": step, "seconds": seconds, "arm": arm, "seed": seed, "config": asdict(config),
         "sources": sources, "goal_rule": GOAL_RULE}, default=str))
    for name in ("eqx", "json"):
        os.replace(directory / f"ckpt_new.{name}", directory / f"ckpt.{name}")


def train_arm(arm, seed, preset="s5m", steps=2500, batch=64, rate=1e-3, dropout=0.1, ckpt_minutes=5.0,
              run_root=None, log=print):
    """Train one arm, writing checkpoints and config json. Returns (run directory, result dict)."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    pairs_path = OUT / f"pairs_seed{seed}.npz"
    if not pairs_path.exists():
        from experiments.lmouth_pairs import build

        build(seed, "infonce")
    with np.load(pairs_path, allow_pickle=False) as saved:
        pairs = {key: saved[key] for key in saved.files}
    train_texts = pairs["texts"][pairs["group"] == "train"].astype(str)
    train_sentences = pairs["sentences"][pairs["group"] == "train"].astype(str)
    vocabulary = lm_mouth.make_vocabulary(train_texts, train_sentences)
    config = lm_mouth.config_of(preset, len(vocabulary) + 4, pairs["latents"].shape[1], prompt_length=PROMPT_LENGTH,
                                steps=steps, batch=batch, rate=rate, dropout=dropout)
    if arm == "prompt_only":
        config = lm_mouth.Config(**{**asdict(config), "soft_tokens": 0})
    data = encode_all(pairs, config, vocabulary, arm, seed)
    train = {key: jnp.asarray(value, jnp.float32) if key == "latents" else jnp.asarray(value)
             for key, value in data["train"].items()}
    train_latents = pairs["latents"][pairs["group"] == "train"]
    fit = training_rows(data, pairs)  # `train` above holds every row, for the dev evaluation only
    fit = {key: jnp.asarray(value, jnp.float32) if key == "latents" else jnp.asarray(value) for key, value in fit.items()}

    run_dir = (run_root or OUT) / f"{arm}_seed{seed}"
    lm_mouth.with_vocabulary(vocabulary)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "vocab.json").write_text(json.dumps(vocabulary))
    sources = {"pairs": str(pairs_path), "pairs_fingerprint": fingerprint([pairs_path]),
               "training_rows": int(len(train_latents))}
    ckpt, resume_step = newest_checkpoint(run_dir)
    key = jax.random.key(seed)
    if ckpt is not None:
        loaded = eqx.tree_deserialise_leaves(ckpt, {"params": eqx.filter(lm_mouth.Mouth(config, key), eqx.is_array),
                                                    "state": lm_mouth.start(config, key, train_latents)[1]})
        params, state = loaded["params"], loaded["state"]
        log(f"{arm} seed {seed}: resume from step {resume_step} in {ckpt.name}")
    else:
        params, state = lm_mouth.start(config, key, train_latents)
    parameters = lm_mouth.count_parameters(lm_mouth.with_parameters(config, params, train_latents))
    if steps % LOG_PARTS or resume_step % (steps // LOG_PARTS):
        raise ValueError("steps and the resumed step must be multiples of the number of log parts")
    size, seconds, history = steps // LOG_PARTS, 0.0, []
    go = jax.jit(lambda p, s, first: lm_mouth.train_part(p, s, fit, key, first, config, size))
    for done in range(resume_step, steps, size):
        clock = time.perf_counter()
        params, state, losses = go(params, state, done)
        spent = time.perf_counter() - clock
        seconds += spent
        losses = np.asarray(losses)
        if not np.isfinite(losses).all():
            raise RuntimeError(f"NaN or infinity in the loss of {arm}, part {done // size}")
        model = lm_mouth.with_parameters(config, params, train_latents)
        perplexity, exact = evaluate(model, config, train, data["dev_rows"][:DEV_EVAL_ROWS])
        entry = {"step": done + size, "loss": float(losses.mean()), "dev_perplexity": perplexity,
                 "dev_exact": exact, "steps_per_second": size / spent, "seconds_total": seconds}
        history.append(entry)
        log(f"{arm} seed {seed}: {json.dumps(entry)}")
        save_checkpoint(run_dir, params, state, done + size, seconds, config, arm, seed, sources)
    model = lm_mouth.with_parameters(config, params, train_latents)
    perplexity, exact = evaluate(model, config, train, data["dev_rows"])
    result = {"arm": arm, "seed": seed, "preset": preset, "parameters": parameters, "steps": steps,
              "seconds": seconds, "device": str(jax.devices()[0].device_kind), "goal_rule": GOAL_RULE,
              "sources": sources, "history": history, "final_dev_perplexity": perplexity, "final_dev_exact": exact,
              "vocabulary": len(vocabulary), "config": asdict(config)}
    (run_dir / "config.json").write_text(json.dumps(result, indent=1, default=str))
    return run_dir, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", choices=["train"])
    parser.add_argument("--arm", choices=ARMS, default="mouth")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--preset", choices=tuple(lm_mouth.PRESETS), default="s5m")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--set", nargs="*", default=[], help="rate=1e-3 dropout=0.0 ...")
    given = parser.parse_args()
    changes = {name: json.loads(value) for name, value in (one.split("=") for one in given.set)}
    train_arm(given.arm, given.seed, given.preset, given.steps, given.batch, **changes)
