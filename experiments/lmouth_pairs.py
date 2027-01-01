"""The (prompt, latent, sentence) pairs for the language-model mouth, read out of a frozen core.

    build --seed S [--arm infonce]    pairs, latents and the record -> .data/lm_mouth/pairs_seedS.npz
    show  --seed S                    counts of every group, and a few example rows (CPU)

A worktree has no checkpoints: set JEPA_PLAY_MAIN to the checkout that holds `.checkpoints/tiny_core` (J08),
`.data/core` (J08's records) and `.data/solved` (J07's answer vectors).

With --state post, write post/pairs_seedS.npz and a train-only shard, reading think(z,4)[-1] before the head.
The descriptive default z0 reads the encoded state of the frozen core BEFORE the predictor (thinking) steps, from
the full scene and question of the row (harness choice). No mouth ever changes the core. The core is read with
J08's own word table, `core.make_vocabulary` over J08's train rows (`tiny_core.split_masks`, 135 words at seed 0);
`build` fails unless the core, read this way, is right on every J08 train row it was right on in J08.
Without a J08 checkpoint, `--arm classes --train-core-steps N` trains a small core on answer classes only (no
teacher files needed) with the same word table; there is no J08 record to reproduce, so that core's train accuracy
is recorded and not gated. The real J08 cores come from `experiments/tiny_core.py train --arm infonce`.

THE RULES, protocol version 2, written before any mouth was scored under it. They fix the splits, the prompts, the
twin and the cells of `experiments/lmouth_honesty.py`; the numbers under them decide G8's smoke claim.

Version 1 gave the mouth the full scene and question, so the prompt already held the sentence and the cells could
not show whether a mouth reads its latent (review M2R, B2). Version 2 changes the mouth's prompt and the twin. The
gates, the splits, the caps and the sentences are unchanged.

- The mouth and the twin see one fixed prompt, "what is there?", and no scene. Reason: a question that names a side
  ("who stands at the top?") would give the side away, so only a fixed question leaves everything to the latent.
- The prompt-only arm has no latent and keeps the full scene and question of the row.
- Training uses only rows whose card split is "train", and only two wordings per card. `tune` is free to look at.
- The cells score on rows the mouth never saw: the "test_combination" cards (held-out combinations and new pairs),
  the "test_wording" cards (known recipes, held-out wordings) and the "test_longer" cards.
- The sentences the mouth learns: level 2 in the tiny mouth's caption form ("a star on the left.", the absolute
  place of the answer object), level 1 as "goes with the {answer}.", level 3 as "the {x} is on the {side} of the
  {y}." or "it cannot be told.". These are the sentence forms of `experiments/tiny_mouth.py` and the ladder;
  the real sentences come with the corpus of M4.
- All three arms take the same steps and batch.
- The twin is a shuffled-pairs twin: whole training rows (input sentence, targets, mask) are permuted against the
  latents, within each level, with one permutation (seed 8000 + seed). A twin permuting only latents would be the
  prompt-keeping control; with one fixed prompt the two are the same thing.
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
from experiments import tiny_core
from jepa_play.cards.ladder import CANNOT_TELL, make_ladder
from jepa_play.cards.sides import SIDES, captions_for
from jepa_play.cards.shapes import OBJECTS

OUT = ROOT / ".data" / "lm_mouth"
# A worktree has no checkpoints; JEPA_PLAY_MAIN names the checkout that has them.
MAIN = Path(os.environ.get("JEPA_PLAY_MAIN", ROOT))
CORE_CHECKPOINT_DIRS = [ROOT / ".checkpoints" / "tiny_core", MAIN / ".checkpoints" / "tiny_core"]

PROTOCOL = 2  # the version of THE RULES above; a pairs file of another version is refused
MOUTH_PROMPT = "what is there?"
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


def public_path(path):
    """A path fit for a published record: relative to the checkout that holds it, else the bare file name."""
    for base in (ROOT, MAIN):
        if Path(path).resolve().is_relative_to(base.resolve()):
            return str(Path(path).resolve().relative_to(base.resolve()))
    return Path(path).name


def core_rows(seed):
    """J08's rows in J08's order: (cards, card of every row, texts, J08's train mask)."""
    cards = make_ladder(seed)
    rows = [(i, w, text) for i, card in enumerate(cards) for w, text in enumerate(card["questions"])]
    card, wording = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    return cards, card, [r[2] for r in rows], tiny_core.split_masks(cards, card, wording)[0]


def core_vocabulary(seed):
    """The word table of a J08 core, by J08's own rule: the words of its train rows, not of every train-split row."""
    from jepa_play import core

    _, _, texts, train = core_rows(seed)
    return core.make_vocabulary([texts[i] for i in np.flatnonzero(train)])


def train_small_core(seed, steps):
    """The fallback when no J08 checkpoint exists: a classes core on answer numbers, no teacher files.

    It reads the same train rows and word table as J08.
    """
    import jax
    import jax.numpy as jnp

    from jepa_play import core

    cards, card, all_texts, train = core_rows(seed)
    texts = [all_texts[i] for i in np.flatnonzero(train)]
    answers = sorted({one["answer"] for one in cards})
    answer_id = np.array([answers.index(one["answer"]) for one in cards])[card][train]
    config = core.Config(arm="classes", outputs=len(answers), steps=steps, rate=1e-3, batch=(64, 0, 0))
    vocabulary = core_vocabulary(seed)
    data = {"numbers": jnp.asarray(core.encode_words(texts, vocabulary, CORE_LENGTH)),
            "answer_id": jnp.asarray(answer_id), "targets": jnp.zeros((len(answers), config.outputs), jnp.float32),
            "rows": jnp.asarray(np.stack([np.arange(len(texts))] * 3)), "count": jnp.asarray([len(texts), 0, 0], jnp.int32)}
    params, state = core.start(config, jax.random.key(1000 + seed))
    params, _, _ = core.train_part(params, state, data, jax.random.key(2000 + seed), 0, config, steps)
    guess = core.run_core(core.with_parameters(config, params), np.asarray(data["numbers"]), (config.thinking,))[1]
    right = int((guess[config.thinking].argmax(1) == answer_id).sum())
    return config, params, {"arm": "classes", "fallback": True, "steps": steps,
                            "train_rows": len(texts), "train_rows_right": right}


def require_reproduced(right_in_j08, right_now):
    """Fails if a row the core answered in J08 is answered wrongly now: the core is then not read as it was trained."""
    lost = int((np.asarray(right_in_j08) & ~np.asarray(right_now)).sum())
    if lost:
        raise ValueError(f"the core does not reproduce J08: {lost} of {int(np.sum(right_in_j08))} train rows it "
                         "answered right in J08 are wrong now (wrong word table or wrong checkpoint)")


def check_core(seed, checkpoint, config, params, vocabulary):
    """The core's own answer (nearest teacher vector after thinking) on J08's train rows, against J08's record."""
    from jepa_play import core

    _, _, texts, train = core_rows(seed)
    records = [base / ".data" / "core" / f"{checkpoint.stem}.npz" for base in (ROOT, MAIN)]
    teachers = [base / ".data" / "solved" / f"predictions_seed{seed}.npz" for base in (ROOT, MAIN)]
    record, teacher = (next((p for p in paths if p.exists()), None) for paths in (records, teachers))
    if record is None or teacher is None:
        raise FileNotFoundError(f"need J08's record {checkpoint.stem}.npz and J07's predictions_seed{seed}.npz; "
                                "set JEPA_PLAY_MAIN to the checkout that has them")
    rows = np.flatnonzero(train)
    with np.load(record) as saved:
        if saved["texts"].tolist() != texts or not np.array_equal(saved["train"], train):
            raise ValueError("J08's record has other rows than these cards")
        answer_id, answers = saved["answer_id"][rows], saved["answers"].tolist()
        if sorted(answers) != sorted([*OBJECTS, CANNOT_TELL, "left", "right", "pong"]):
            raise ValueError("unexpected J08 answer vocabulary")
        right_in_j08 = saved[f"trained, K={config.thinking}"][rows] == answer_id
    with np.load(teacher) as saved:
        if saved["answers"].tolist() != answers:
            raise ValueError("J07's answers are not those of J08")
        targets = core.scaled_targets(saved["answer_vectors"], saved["mean_answer"])[0]
    numbers = core.encode_words([texts[i] for i in rows], vocabulary, CORE_LENGTH)
    guess = core.run_core(core.with_parameters(config, params), numbers, (config.thinking,))[1][config.thinking]
    right_now = tiny_core.pick(guess, targets, config.arm) == answer_id
    require_reproduced(right_in_j08, right_now)
    return {"train_rows": len(rows), "right_in_j08": int(right_in_j08.sum()), "right_now": int(right_now.sum())}


def extract_states(model, numbers, state):
    import jax

    def one(text):
        z = model.encode(text)
        return model.think(z, 4)[-1] if state == "post" else z

    batch = jax.jit(jax.vmap(one))
    return np.concatenate([np.asarray(batch(numbers[i:i + 1024])) for i in range(0, len(numbers), 1024)])


def core_latents(seed, checkpoint, train_core_steps, texts, state="z0"):
    """Frozen states, word table and reproduction receipt. Never use answer logits as states."""
    from jepa_play import core

    vocabulary = core_vocabulary(seed)
    if state == "post" and checkpoint is None:
        raise FileNotFoundError("post extraction requires J08")
    if checkpoint is not None:
        config, params, meta = read_core(checkpoint)
        if state == "post" and (config.arm != "infonce" or config.thinking != 4 or meta["seed"] != seed):
            raise ValueError("post requires the matching four-step InfoNCE checkpoint")
        record = check_core(seed, checkpoint, config, params, vocabulary)
    elif train_core_steps:
        config, params, meta = train_small_core(seed, train_core_steps)
        record = {"train_rows": meta["train_rows"], "right_now": meta["train_rows_right"], "right_in_j08": None}
    else:
        raise FileNotFoundError(
            f"no J08 checkpoint for seed {seed}; set JEPA_PLAY_MAIN, run experiments/tiny_core.py train, "
            "or pass --train-core-steps N for a fallback core")
    numbers = core.encode_words(texts, vocabulary, CORE_LENGTH)
    model = core.with_parameters(config, params)
    states = extract_states(model, numbers, state)
    return np.asarray(states, np.float32), config, vocabulary, meta, record


def fingerprint(paths):
    """A short hash of the inputs a run read, for the config json of every run."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()[:16]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def row_ids(pairs):
    return list(zip(pairs["card"].tolist(), pairs["wording"].tolist()))


def validate_rows(pairs, seed, train_only=False):
    groups = {"train": ("train", "")}
    if not train_only:
        groups.update(dev=("tune", ""), **EVAL_CELLS)
    group = pairs["group"]
    if set(group) != set(groups) or len(set(row_ids(pairs))) != len(group):
        raise ValueError("missing group or duplicate row ID")
    if (pairs["objects"].tolist() != list(OBJECTS) or pairs["sides"].tolist() != list(SIDES)
            or not np.all(pairs["prompts"] == MOUTH_PROMPT)):
        raise ValueError("changed vocabulary or fixed prompt")
    train = group == "train"
    if (set(pairs["texts"][train]) & set(pairs["texts"][~train]) or
            not np.all(np.unique(pairs["card"][train], return_counts=True)[1] == WORDINGS_PER_CARD)):
        raise ValueError("training text overlap or wrong wording count")
    for name, (split, held) in groups.items():
        mask = group == name
        if not (np.all(pairs["split"][mask] == split) and np.all(pairs["held_out"][mask] == held)):
            raise ValueError(f"wrong split for {name}")
        if name in ("new_combination", "new_pair") and not np.all(pairs["level"][mask] == 2):
            raise ValueError("expected level 2")
        if seed == 0 and mask.sum() != (4602 if name == "train" else 1500):
            raise ValueError(f"unexpected seed-0 count for {name}")


def train_shard(pairs):
    return {k: v if k in ("objects", "sides", "protocol") else v[pairs["group"] == "train"]
            for k, v in pairs.items()}


def build(seed, arm, train_core_steps=0, state="z0"):
    """Separate post and descriptive z0 artifacts; record construction hashes for each new build."""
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
    checkpoint_hash = sha256(checkpoint) if checkpoint else None
    latents, core_config, core_vocab, meta, record = core_latents(seed, checkpoint, train_core_steps, texts, state)
    if checkpoint and sha256(checkpoint) != checkpoint_hash:
        raise ValueError("checkpoint changed during extraction")
    if state == "post" and seed == 0 and (len(core_vocab) != 135 or set(record.values()) != {32151}):
        raise ValueError("expected J08 seed-0 vocabulary and full reproduction")
    flat = {key: np.array([row[key] for row in sum((groups[n] for n in ("train", "dev", *EVAL_CELLS)), [])])
            for key in ("card", "wording", "level", "split", "held_out", "object", "side")}
    group = np.array(order)
    directory = OUT / "post" if state == "post" else OUT
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"pairs_seed{seed}.npz"
    pairs = dict(**flat, group=group, texts=np.array(texts),
             prompts=np.array([MOUTH_PROMPT] * len(texts)), protocol=np.array(PROTOCOL),
             sentences=np.array(sentences), objects=np.array(OBJECTS), sides=np.array(SIDES), latents=latents)
    validate_rows(pairs, seed)
    np.savez(path, **pairs)
    hashes = {"checkpoint": checkpoint_hash, "vocab": digest(core_vocab), "row_ids": digest(row_ids(pairs)),
              "pairs": sha256(path)}
    if state == "post":
        train_path = directory / f"train_seed{seed}.npz"
        np.savez(train_path, **train_shard(pairs))
        hashes["train"] = sha256(train_path)
    print(state, "sha256", hashes, "J08", record, "vocab", len(core_vocab), "pairs", latents.shape,
          {name: len(rows) for name, rows in groups.items()})
    path.with_suffix(".json").write_text(json.dumps({
        "state": state, "extractor": 1, "sha256": hashes,
        "seed": seed, "protocol": PROTOCOL, "mouth_prompt": MOUTH_PROMPT, "core_arm": arm,
        "core_checkpoint": None if checkpoint is None else public_path(checkpoint), "core_config": asdict(core_config),
        "core_reproduces_j08": record, "latents": "think(z0,4)[-1]" if state == "post" else "z0 before thinking",
        "core_meta_fallback": {k: v for k, v in meta.items() if k != "log"}, "core_vocab": len(core_vocab),
        "groups": {name: int(np.sum(group == name)) for name in np.unique(group)},
        "rules": {"wordings_per_card": WORDINGS_PER_CARD, "dev_cap": DEV_CAP, "eval_cap": EVAL_CAP,
                  "prompt_length": PROMPT_LENGTH, "twin_rng": TWIN_RNG, "eval_cells": EVAL_CELLS}}, indent=1, default=str))
    return groups


def read_pairs(path):
    """The arrays of a pairs file; a file of another protocol version is refused."""
    with np.load(path, allow_pickle=False) as saved:
        pairs = {key: saved[key] for key in saved.files}
    if "protocol" not in pairs or int(pairs["protocol"]) != PROTOCOL:
        raise ValueError(f"{Path(path).name} is not of protocol version {PROTOCOL}: build it again")
    return pairs


def show(seed, state="z0"):
    path = (OUT / "post" if state == "post" else OUT) / f"pairs_seed{seed}.npz"
    with np.load(path, allow_pickle=False) as saved:
        print("protocol:", int(saved["protocol"]), "| fingerprint:", fingerprint([path]))
        group = saved["group"]
        print("groups:", {name: int(np.sum(group == name)) for name in np.unique(group)})
        for name in np.unique(group):
            rows = np.flatnonzero(group == name)
            print(f"\n{name}: levels {dict(zip(*np.unique(saved['level'][rows], return_counts=True)))}")
            for i in rows[:2]:
                print("  core reads:", saved["texts"][i])
                print("  mouth prompt:", saved["prompts"][i])
                print("  latent says:", saved["sentences"][i])
        print("\nlatent shape:", saved["latents"].shape if "latents" in saved else "missing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", choices=["build", "show"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--state", choices=("z0", "post"), default="z0")
    parser.add_argument("--arm", default=DEFAULT_ARM)
    parser.add_argument("--train-core-steps", type=int, default=0, help="train a fallback core when no checkpoint exists")
    given = parser.parse_args()
    if given.job == "build":
        build(given.seed, given.arm, given.train_core_steps, given.state)
    else:
        show(given.seed, given.state)
