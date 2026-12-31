"""The (prompt, latent, sentence) pairs for the language-model mouth, read out of a frozen core.

    build --seed S [--arm infonce]    pairs, latents and the record -> .data/lm_mouth/pairs_seedS.npz
    show  --seed S                    counts of every group, and a few example rows (CPU)

The core is frozen: its latents are read out once with `core.run_core` (the encoded state z, before the predictor
steps), and no mouth ever changes it. Without a J08 checkpoint, `--arm classes --train-core-steps N` trains a
small core on answer classes only (no teacher files needed); the real J08 cores come from
`experiments/tiny_core.py train --arm infonce`, which is the canonical path.

THE RULES, written before any mouth was trained or scored. They fix the splits, the twin and the cells of
`experiments/lmouth_honesty.py`; the numbers under them decide G8's smoke claim.

- Training uses only rows whose card split is "train", and only two wordings per card. `tune` is free to look at.
- The cells score on rows the mouth never saw: the "test_combination" cards (held-out combinations and new pairs),
  the "test_wording" cards (known recipes, held-out wordings) and the "test_longer" cards.
- The sentences the mouth learns: level 2 in the tiny mouth's caption form ("a star on the left.", the absolute
  place of the answer object), level 1 as "goes with the {answer}.", level 3 as "the {x} is on the {side} of the
  {y}." or "it cannot be told.". These are the sentence forms of `experiments/tiny_mouth.py` and the ladder;
  the real sentences come with the corpus of M4.
- The prompt-only arm and the twin see the same prompts and latents with the same steps and batch. The twin's
  sentence targets are permuted within each level (seed 8000 + seed), so its latent says nothing.
- Caps select which rows exist at all; they are fixed here, before scoring, not chosen after a look.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jepa_play.cards.ladder import CANNOT_TELL, make_ladder
from jepa_play.cards.sides import SIDES, captions_for
from jepa_play.cards.shapes import OBJECTS

OUT = ROOT / ".data" / "lm_mouth"
# A worktree has no checkpoints; JEPA_PLAY_MAIN names the checkout that has them.
MAIN = Path(os.environ.get("JEPA_PLAY_MAIN", ROOT))
CORE_CHECKPOINT_DIRS = [ROOT / ".checkpoints" / "tiny_core", MAIN / ".checkpoints" / "tiny_core"]

DEFAULT_ARM = "infonce"
WORDINGS_PER_CARD = 2  # training rows per card
DEV_CAP = 1500
EVAL_CAP = 1500  # per cell, over all wordings
TRAIN_RNG, DEV_RNG, EVAL_RNG, TWIN_RNG = 5000, 6000, 7000, 8000
EVAL_CELLS = {"new_combination": ("test_combination", "object_side"), "new_pair": ("test_combination", "pair"),
              "new_wording": ("test_wording", "wording"), "longer": ("test_longer", "length")}
PROMPT_LENGTH, CORE_LENGTH = 72, 72  # the mouth's prompt window and the core's text window; J08's FULL_LENGTH is 72


def sentence_for(card):
    """(sentence, object id, side id). The side is -1 when no side is part of what the latent holds.

    An answer that is not a drawable object ("pong" of level 1) gets the object id -1: it is scored as nothing.
    """
    answer, ask, level = card["answer"], card["recipe"][1], card["level"]
    if level == 1:
        return f"goes with the {answer}.", OBJECTS.index(answer) if answer in OBJECTS else -1, -1
    if level == 2:
        side = ask[1]
        return captions_for(answer, side)[1] + ".", OBJECTS.index(answer), SIDES.index(side)
    if answer == CANNOT_TELL:
        return "it cannot be told.", -1, -1
    x, side = ask[1], answer
    return f"the {x} is on the {side} of the {y_of(card)}.", OBJECTS.index(x), SIDES.index(side)


def y_of(card):
    _, (_, _, y) = card["recipe"]
    return y


def build_rows(seed):
    """One row per (card, wording): the prompt text, the sentence, the truth pair and where the row belongs."""
    rows = []
    for card_index, card in enumerate(make_ladder(seed)):
        sentence, object_id, side_id = sentence_for(card)
        for wording, text in zip(card["wordings"], card["questions"]):
            rows.append({"text": text, "sentence": sentence, "card": card_index, "wording": wording,
                         "level": card["level"], "split": card["split"], "held_out": card["held_out"],
                         "object": object_id, "side": side_id})
    return rows


def pick(rows, seed, salt, cap):
    """Deterministic cap: all rows if few enough, else a fixed random subset. Order stays the rows' order."""
    if len(rows) <= cap:
        return rows
    chosen = np.sort(np.random.default_rng(seed + salt).choice(len(rows), cap, replace=False))
    return [rows[i] for i in chosen]


def select(rows, seed):
    """The frozen row groups. Training rows first, then dev, then the eval cells. Nothing appears twice."""
    train = []
    by_card = {}
    for row in rows:
        if row["split"] == "train":
            by_card.setdefault(row["card"], []).append(row)
    rng = np.random.default_rng(seed + TRAIN_RNG)
    for card in sorted(by_card):
        chosen = rng.choice(len(by_card[card]), min(WORDINGS_PER_CARD, len(by_card[card])), replace=False)
        train += [by_card[card][i] for i in sorted(chosen)]
    dev = pick([row for row in rows if row["split"] == "tune"], seed + 1000, DEV_RNG, DEV_CAP)
    cells = {}
    taken_texts = {row["text"] for row in train} | {row["text"] for row in dev}
    for name, (split, held_out) in EVAL_CELLS.items():
        cell = [row for row in rows if row["split"] == split and row["held_out"] == held_out]
        if any(row["text"] in taken_texts for row in cell):
            raise ValueError(f"an eval row of {name} is also a training or dev row")
        cells[name] = pick(cell, seed + 2000, EVAL_RNG, EVAL_CAP)
        taken_texts |= {row["text"] for row in cells[name]}
    return {"train": train, "dev": dev, **cells}


def core_checkpoint(seed, arm, dirs=CORE_CHECKPOINT_DIRS):
    """The newest J08 checkpoint of this arm and seed, or None."""
    for directory in dirs:
        path = Path(directory) / f"{arm}_seed{seed}.eqx"
        if path.exists():
            return path
    return None


def read_core(path):
    """(config, parameters) of a J08 checkpoint. The config json sits next to it or in .data/core."""
    import equinox as eqx
    import jax

    from jepa_play import core

    meta = None
    for directory in (path.parent, ROOT / ".data" / "core", MAIN / ".data" / "core"):
        candidate = Path(directory) / path.with_suffix(".json").name
        if candidate.exists():
            meta = json.loads(candidate.read_text())
            break
    if meta is None:
        raise FileNotFoundError(f"no config json for {path}")
    config = core.Config(**meta["config"])
    params = core.start(config, jax.random.key(1000 + meta["seed"]))[0]
    return config, eqx.tree_deserialise_leaves(path, params), meta


def train_small_core(seed, steps):
    """The fallback when no J08 checkpoint exists: a classes core on answer numbers, no teacher files."""
    import jax
    import jax.numpy as jnp

    from jepa_play import core

    rows = build_rows(seed)
    texts = [row["text"] for row in rows if row["split"] == "train"]
    answers = sorted({card["answer"] for card in make_ladder(seed)})
    answer_id = np.array([answers.index(card["answer"]) for card in make_ladder(seed) if card["split"] == "train"])
    config = core.Config(arm="classes", outputs=len(answers), steps=steps, rate=1e-3, batch=(64, 0, 0))
    data = {"numbers": jnp.asarray(core.encode_words(texts, core.make_vocabulary(texts), CORE_LENGTH)),
            "answer_id": jnp.asarray(answer_id), "targets": jnp.zeros((len(answers), config.outputs), jnp.float32),
            "rows": jnp.asarray(np.stack([np.arange(len(texts))] * 3)), "count": jnp.asarray([len(texts), 0, 0], jnp.int32)}
    params, state = core.start(config, jax.random.key(1000 + seed))
    params, _, _ = core.train_part(params, state, data, jax.random.key(2000 + seed), 0, config, steps)
    return config, params, {"arm": "classes", "fallback": True, "steps": steps}


def core_latents(seed, checkpoint, train_core_steps, texts):
    """The frozen core's state z for every text, and the core's training vocabulary."""
    from jepa_play import core

    if checkpoint is not None:
        config, params, meta = read_core(checkpoint)
    elif train_core_steps:
        config, params, meta = train_small_core(seed, train_core_steps)
    else:
        raise FileNotFoundError(
            f"no J08 checkpoint for seed {seed} in {[str(d) for d in CORE_CHECKPOINT_DIRS]}; "
            "run experiments/tiny_core.py train, or pass --train-core-steps N for a fallback core")
    train_texts = [row["text"] for row in build_rows(seed) if row["split"] == "train"]
    vocabulary = core.make_vocabulary(train_texts)
    numbers = core.encode_words(texts, vocabulary, CORE_LENGTH)
    model = core.with_parameters(config, params)
    states, _ = core.run_core(model, numbers, (config.thinking,))
    return np.asarray(states, np.float32), config, vocabulary, meta


def fingerprint(paths):
    """A short hash of the inputs a run read, for the config json of every run."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()[:16]


def build(seed, arm, train_core_steps=0):
    """Pairs, latents, selection and the frozen rules -> pairs_seed{seed}.npz. Returns the selection."""
    from dataclasses import asdict

    rows = build_rows(seed)
    groups = select(rows, seed)
    order, texts, sentences = [], [], []
    for name in ("train", "dev", *EVAL_CELLS):
        for row in groups[name]:
            order.append(name)
            texts.append(row["text"])
            sentences.append(row["sentence"])
    checkpoint = core_checkpoint(seed, arm)
    latents, core_config, core_vocab, meta = core_latents(seed, checkpoint, train_core_steps, texts)
    flat = {key: np.array([row[key] for row in sum((groups[n] for n in ("train", "dev", *EVAL_CELLS)), [])])
            for key in ("card", "wording", "level", "split", "held_out", "object", "side")}
    group = np.array(order)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"pairs_seed{seed}.npz", **flat, group=group, texts=np.array(texts),
             sentences=np.array(sentences), objects=np.array(OBJECTS), sides=np.array(SIDES), latents=latents)
    (OUT / f"pairs_seed{seed}.json").write_text(json.dumps({
        "seed": seed, "core_arm": arm, "core_checkpoint": str(checkpoint), "core_config": asdict(core_config),
        "core_meta_fallback": meta, "core_vocab": len(core_vocab),
        "groups": {name: int(np.sum(group == name)) for name in np.unique(group)},
        "rules": {"wordings_per_card": WORDINGS_PER_CARD, "dev_cap": DEV_CAP, "eval_cap": EVAL_CAP,
                  "prompt_length": PROMPT_LENGTH, "twin_rng": TWIN_RNG, "eval_cells": EVAL_CELLS}}, indent=1, default=str))
    return groups


def show(seed):
    with np.load(OUT / f"pairs_seed{seed}.npz", allow_pickle=False) as saved:
        group = saved["group"]
        print("groups:", {name: int(np.sum(group == name)) for name in np.unique(group)})
        for name in np.unique(group):
            rows = np.flatnonzero(group == name)
            print(f"\n{name}: levels {dict(zip(*np.unique(saved['level'][rows], return_counts=True)))}")
            for i in rows[:2]:
                print("  prompt:", saved["texts"][i])
                print("  latent says:", saved["sentences"][i])
        print("\nlatent shape:", saved["latents"].shape if "latents" in saved else "missing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", choices=["build", "show"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--arm", default=DEFAULT_ARM)
    parser.add_argument("--train-core-steps", type=int, default=0, help="train a fallback core when no checkpoint exists")
    given = parser.parse_args()
    if given.job == "build":
        build(given.seed, given.arm, given.train_core_steps)
    else:
        show(given.seed)
