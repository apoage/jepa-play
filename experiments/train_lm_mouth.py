"""Train the language-model mouth on (prompt, latent, sentence) pairs of a frozen core.

    train --arm mouth --seed 0 --preset s5m [--steps N] [--set rate=1e-3 ...]
        one arm -> .data/lm_mouth/<arm>_seed<seed>/ with checkpoints, vocab and config json (CPU, under an hour)

Arms: `mouth` reads the latent and the fixed prompt; `twin` is the shuffled-pairs twin: whole training rows (input
sentence, targets, mask) permuted against the latents with one permutation within each level (seed 8000 + seed). A
twin permuting only latents would be the prompt-keeping control (the same thing under protocol 2's fixed prompt).
`prompt_only` has no projector (soft_tokens = 0) and reads the full scene and question. The rules are in
experiments/lmouth_pairs.py. A checkpoint is resumed or loaded only if pairs fingerprint, training rows, config,
seed and arm are equal to this run's; otherwise it is refused.

A worktree has no checkpoints: set JEPA_PLAY_MAIN to the checkout that has them.

Cross-entropy on the sentence tokens only; the latent enters through stop_gradient, so no gradient reaches the
core. --state post reads only post/train_seedS.npz; no dev generation or held rows. Legacy z0 logs dev
perplexity and exact match every tenth of the run on `tune` rows. The run checkpoints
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
from experiments.lmouth_pairs import OUT, PROMPT_LENGTH, fingerprint, read_pairs, sha256, validate_rows
from jepa_play import lm_mouth

ARMS = ("mouth", "twin", "prompt_only")
LOG_PARTS = 10
DEV_EVAL_ROWS = 150  # of the dev rows, looked at during training; the final dev number uses all of them
GOAL_RULE = ("the mouth describes the latent, not the prompt: with the prompt of A and the latent of B it says "
             "B's sentence, clearly above the twin on the unseen combinations; the cells are in "
             "experiments/lmouth_honesty.py and were frozen before scoring")


def asdict(config):
    return {field: getattr(config, field) for field in config.__dataclass_fields__}


def twin_source(pairs, seed):
    """For every row the row whose sentence the twin learns: training rows permuted within each level."""
    group, level = pairs["group"], pairs["level"]
    train = np.flatnonzero(group == "train")
    rng = np.random.default_rng(seed + 8000)
    source = np.arange(len(group))
    for one_level in np.unique(level[train]):
        rows = train[level[train] == one_level]
        source[rows] = rng.permutation(rows)
    return source


def arm_texts(pairs, arm):
    """The prompts of an arm: the full scene and question for prompt_only, the fixed prompt for the others."""
    return pairs["texts" if arm == "prompt_only" else "prompts"].astype(str)


def vocabulary_of(pairs):
    """The mouth's word table: training rows only (and the fixed prompt, which is the same in every row)."""
    train = pairs["group"] == "train"
    return lm_mouth.make_vocabulary([*pairs["texts"][train].astype(str), *pairs["prompts"][train].astype(str)],
                                    pairs["sentences"][train].astype(str))


def encode_all(pairs, config, vocabulary, arm, seed):
    """Token ids for every row, the dev row numbers, and two leakage checks. Raises on unknown sentence words."""
    prompts = lm_mouth.encode(arm_texts(pairs, arm), vocabulary, config.prompt_length)
    sentences = pairs["sentences"].astype(str)
    sentence_ids = np.stack([lm_mouth.encode_sentence(s, vocabulary, config.sentence_length) for s in sentences])
    for name in np.unique(pairs["group"]):
        rows = np.flatnonzero(pairs["group"] == name)
        if name == "train":
            continue  # held-out wordings may bring words the training prompts never had
        if (sentence_ids[rows] == lm_mouth.UNKNOWN).any():
            raise ValueError(f"a sentence of {name} has an unknown word: the sentence vocabulary leaked out of training")
    if arm == "twin":
        sentence_ids = sentence_ids[twin_source(pairs, seed)]  # input, targets and mask move together
    return {
        "train": {"prompts": prompts, "latents": pairs["latents"], "answers_in": sentence_ids[:, :-1].copy(),
                  "targets": sentence_ids[:, 1:].copy()},
        "dev_rows": np.flatnonzero(pairs["group"] == "dev"),
    }


def run_setup(arm, seed, preset, steps, batch=64, rate=1e-3, dropout=0.1, post=False):
    """(pairs, vocabulary, config, sources) of a run: everything that says what a checkpoint of it was made from."""
    path = OUT / "post" / f"train_seed{seed}.npz" if post else OUT / f"pairs_seed{seed}.npz"
    pairs = read_pairs(path)
    if post:
        validate_rows(pairs, seed, train_only=True)
    vocabulary = vocabulary_of(pairs)
    if post and seed == 0 and len(vocabulary) != 147:
        raise ValueError("unexpected seed-0 mouth vocabulary")
    config = lm_mouth.config_of(preset, len(vocabulary) + 4, pairs["latents"].shape[1], prompt_length=PROMPT_LENGTH,
                                steps=steps, batch=batch, rate=rate, dropout=dropout)
    if arm == "prompt_only":
        config = lm_mouth.Config(**{**asdict(config), "soft_tokens": 0})
    sources = {"pairs": path.name, "pairs_fingerprint": fingerprint([path]),
               "training_rows": int((pairs["group"] == "train").sum())}
    if post:
        sources["train_sha256"] = sha256(path)
    return pairs, vocabulary, config, sources


def require_same_run(saved, arm, seed, config, sources, where):
    """Refuse a saved state made from other inputs than this run's. It is never relabelled."""
    made = saved.get("sources", {})
    expected = {"arm": arm, "seed": seed, "config": asdict(config),
                "pairs_fingerprint": sources["pairs_fingerprint"], "training_rows": sources["training_rows"]}
    found = {"arm": saved.get("arm"), "seed": saved.get("seed"), "config": saved.get("config"),
             "pairs_fingerprint": made.get("pairs_fingerprint"), "training_rows": made.get("training_rows")}
    if "train_sha256" in sources:
        expected["train_sha256"] = sources["train_sha256"]
        found["train_sha256"] = made.get("train_sha256")
    wrong = [name for name in expected if found[name] != expected[name]]
    if wrong:
        raise ValueError(f"{where} was made by another run (differs in {', '.join(wrong)}): move it aside and train again")


@eqx.filter_jit
def _token_losses(model, prompts, latents, answers_in, targets):
    import optax

    logits = lm_mouth.logits_of(model, prompts, latents, answers_in)
    return optax.softmax_cross_entropy_with_integer_labels(logits, targets)


def training_rows(data, pairs):
    """Only the train-group rows of the encoded arrays: all that an optimizer step may sample from."""
    keep = np.flatnonzero(pairs["group"] == "train")
    return {key: value[keep] for key, value in data["train"].items()}


def evaluate(model, config, train, rows, chunk=500, *, source='lm_mouth.dev'):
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
    ids, texts = lm_mouth.speak(model, prompts, latents, config, source=source)
    truth = [lm_mouth.decode(row) for row in np.asarray(targets)]
    return perplexity, float(np.mean([said == want for said, want in zip(texts, truth)]))


def newest_checkpoint(directory):
    """(path, step) of the single newest checkpoint slot, or (None, 0)."""
    meta_path = Path(directory) / "ckpt.json"
    if not meta_path.exists():
        return None, 0
    return meta_path.with_suffix(".eqx"), json.loads(meta_path.read_text())["step"]


def save_checkpoint(directory, params, state, step, seconds, config, arm, seed, sources, history):
    """One slot, written atomically: a killed run resumes from the newest state, old states are not kept."""
    import os

    import equinox as eqx

    directory.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(directory / "ckpt_new.eqx", {"params": params, "state": state})
    (directory / "ckpt_new.json").write_text(json.dumps(
        {"step": step, "seconds": seconds, "arm": arm, "seed": seed, "config": asdict(config),
         "sources": sources, "goal_rule": GOAL_RULE, "history": history}, default=str))
    for name in ("eqx", "json"):
        os.replace(directory / f"ckpt_new.{name}", directory / f"ckpt.{name}")


def train_arm(arm, seed, preset="s5m", steps=2500, batch=64, rate=1e-3, dropout=0.1, ckpt_minutes=5.0,
              run_root=None, log=print, post=False):
    """Train one arm, writing checkpoints and config json. Returns (run directory, result dict)."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    if not post and not (OUT / f"pairs_seed{seed}.npz").exists():
        from experiments.lmouth_pairs import build

        build(seed, "infonce")
    pairs, vocabulary, config, sources = run_setup(arm, seed, preset, steps, batch, rate, dropout, post)
    run_dir = (run_root or (OUT / "post" if post else OUT)) / f"{arm}_seed{seed}"
    ckpt, resume_step = newest_checkpoint(run_dir)
    for name in ("ckpt.json", "config.json"):  # checked before anything is written
        if (run_dir / name).exists():
            require_same_run(json.loads((run_dir / name).read_text()), arm, seed, config, sources, run_dir / name)
    data = encode_all(pairs, config, vocabulary, arm, seed)
    train = {key: jnp.asarray(value, jnp.float32) if key == "latents" else jnp.asarray(value)
             for key, value in data["train"].items()}
    train_latents = pairs["latents"][pairs["group"] == "train"]
    fit = training_rows(data, pairs)  # `train` above holds every row, for the dev evaluation only
    fit = {key: jnp.asarray(value, jnp.float32) if key == "latents" else jnp.asarray(value) for key, value in fit.items()}

    lm_mouth.with_vocabulary(vocabulary)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "vocab.json").write_text(json.dumps(vocabulary))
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
    if ckpt is not None:
        saved = json.loads((run_dir / "ckpt.json").read_text())
        seconds, history = saved["seconds"], saved.get("history", [])
        if post and len(history) * size != resume_step:
            raise ValueError("missing training trace at resume")
    go = jax.jit(lambda p, s, first: lm_mouth.train_part(p, s, fit, key, first, config, size))
    for done in range(resume_step, steps, size):
        clock = time.perf_counter()
        params, state, losses = go(params, state, done)
        losses = np.asarray(losses)
        spent = time.perf_counter() - clock
        seconds += spent
        if not np.isfinite(losses).all():
            raise RuntimeError(f"NaN or infinity in the loss of {arm}, part {done // size}")
        model = lm_mouth.with_parameters(config, params, train_latents)
        perplexity, exact = (None, None) if post else evaluate(
            model, config, train, data["dev_rows"][:DEV_EVAL_ROWS],
            source=f'lm_mouth.dev.{preset}.{arm}.seed{seed}.step{done + size}')
        entry = {"step": done + size, "loss": float(losses.mean()), "dev_perplexity": perplexity,
                 "dev_exact": exact, "steps_per_second": size / spent, "seconds_total": seconds}
        history.append(entry)
        log(f"{arm} seed {seed}: {json.dumps(entry)}")
        save_checkpoint(run_dir, params, state, done + size, seconds, config, arm, seed, sources, history)
    model = lm_mouth.with_parameters(config, params, train_latents)
    perplexity, exact = (None, None) if post else evaluate(
        model, config, train, data["dev_rows"],
        source=f'lm_mouth.dev.{preset}.{arm}.seed{seed}.step{steps}')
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
    parser.add_argument("--state", choices=("z0", "post"), default="z0")
    parser.add_argument("--preset", choices=tuple(lm_mouth.PRESETS), default="s5m")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--set", nargs="*", default=[], help="rate=1e-3 dropout=0.0 ...")
    given = parser.parse_args()
    changes = {name: json.loads(value) for name, value in (one.split("=") for one in given.set)}
    train_arm(given.arm, given.seed, given.preset, given.steps, given.batch, post=given.state == "post", **changes)
