"""The four honesty cells of the language-model mouth (tree node G8), on combinations it never saw.

    smoke                    score only: all three post-state runs must already pass Q11 (CPU)
    --seed S                 another J08 seed
    toy [--out DIR]          the same cells end to end on a tiny synthetic world: plumbing and tests only; writes
                             toy_honesty.json into DIR or a new temporary directory (also `--mode toy`)

A worktree has no checkpoints: set JEPA_PLAY_MAIN to the checkout that has them.

"Prompt" below is the arm's prompt under protocol 2 of lmouth_pairs.py: the fixed "what is there?" for the mouth
and the twin, the full scene and question for the prompt-only arm. `both` is reported on level-2 rows only.

THE CELLS, frozen together with the rules in experiments/lmouth_pairs.py, before any scoring:

  (a) describe   prompt + its own latent -> the mouth says the latent's sentence. Scored exact, and by parsed
                 object / side / both on the level-2 rows, next to the twin, the prompt-only arm, the nearest
                 training latent and the commonest training sentence of the level.
  (b) swap       prompt of A + latent of B -> the mouth must describe B. Donors come from the same cell and
                 level with another sentence and another truth pair (seed SWAP_RNG + seed). The headline number
                 is swap_both: the share of swaps that name B's object and B's side on new_combination.
  (c) twin       the shuffled-pairs twin, trained on rows whose sentences were permuted within each level: its
                 describe and swap numbers, next to the mouth's.
  (d) empty and noisy latents: what the mouth says to the zero latent, the training mean, and gaussian noise
                 at half and full training scale, behind real prompts. Reported, never hidden: the exact texts,
                 the share naming an object or a side, the share matching an eval sentence, the share naming the
                 prompt row's true object and side, and the share equal to the latent-free commonest output (the
                 commonest output at the zero latent).

THE GATES, frozen before scoring: the swap cell passes for a seed iff, on new_combination level-2 rows,
  mouth swap_both >= SWAP_BOTH_MIN and mouth swap_both - twin swap_both >= SWAP_GAP_MIN.
The trap this guards (21 December 2026): a strong mouth produces something plausible from an empty latent.
"""
import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jepa_play.response import emit_sentences
from experiments.lmouth_pairs import EVAL_CELLS, MOUTH_PROMPT, OUT, core_checkpoint, public_path, read_pairs
from experiments import lmouth_pairs as data
from experiments.lmouth_stream import Responses
from experiments.train_lm_mouth import (ARMS, arm_texts, newest_checkpoint, require_same_run, run_setup,
                                        training_rows, vocabulary_of)
from jepa_play import lm_mouth
from jepa_play.cards.ladder import OPPOSITE

SMOKE_SEED = 0
SWAP_BOTH_MIN = 0.75  # the swap cell passes only above this
SWAP_GAP_MIN = 0.25  # ... and only this far above the twin
SWAP_RNG = 9000  # donor choice, per seed
D_PROBE_ROWS = 200  # prompts of new_combination reused for the empty and noisy latents
D_EXAMPLES = 5


# --- loading trained arms ---


class LmMouthPack:
    """One trained arm behind the interface the cells use: encode prompts, speak sentences."""

    def __init__(self, config, model, vocabulary, source='lm_mouth'):
        self.source = source
        self.config, self.model, self.vocabulary = config, model, vocabulary
        lm_mouth.with_vocabulary(vocabulary)

    def encode(self, texts):
        return lm_mouth.encode(texts, self.vocabulary, self.config.prompt_length)

    def speak(self, prompts, latents):
        return lm_mouth.speak(self.model, prompts, latents, self.config, source=self.source)[1]


def load_run(arm, seed, run_root=None, preset="s5m", steps=2500, post=False):
    """The trained arm as a pack. Refused unless it was made from this pairs file, config, seed and arm."""
    import equinox
    import jax

    directory = (run_root or OUT) / f"{arm}_seed{seed}"
    pairs, vocabulary, config, sources = run_setup(arm, seed, preset, steps, post=post)
    for name in ("config.json", "ckpt.json"):
        require_same_run(json.loads((directory / name).read_text()), arm, seed, config, sources, directory / name)
    if newest_checkpoint(directory)[1] != steps:
        raise ValueError(f"{directory} is not trained to step {steps}")
    if json.loads((directory / "vocab.json").read_text()) != vocabulary:
        raise ValueError(f"{directory} has another word table")
    train_latents = pairs["latents"][pairs["group"] == "train"]
    skeleton = {"params": equinox.filter(lm_mouth.Mouth(config, jax.random.key(seed)), equinox.is_array),
                "state": lm_mouth.start(config, jax.random.key(seed), train_latents)[1]}
    params = equinox.tree_deserialise_leaves(directory / "ckpt.eqx", skeleton)["params"]
    return LmMouthPack(config, lm_mouth.with_parameters(config, params, train_latents), vocabulary,
                       f'lm_mouth.{preset}.{arm}.seed{seed}.step{steps}')


def require_ready(directory, steps):
    """Q11: ten completed parts, stable final three training means, never dev scores."""
    saved = json.loads((directory / "config.json").read_text())
    history = saved.get("history", [])
    if (steps <= 0 or steps % 10 or saved.get("steps") != steps or
            [h["step"] for h in history] != list(range(steps // 10, steps + 1, steps // 10))):
        raise ValueError(f"{directory.name}: incomplete training trace")
    tail = np.asarray([h["loss"] for h in history[-3:]], float)
    if not np.isfinite(tail).all() or np.ptp(tail) > max(.01, .05 * tail.mean()):
        raise ValueError(f"{directory.name}: unstable training trace {tail}; no held score")
    if json.loads((directory / "ckpt.json").read_text()).get("history") != history:
        raise ValueError(f"{directory.name}: inconsistent training trace")
    return tail.tolist()


def verified_pairs(root, seed, checkpoint):
    path = root / f"pairs_seed{seed}.npz"
    receipt = json.loads(path.with_suffix(".json").read_text())
    train_path = root / f"train_seed{seed}.npz"
    pairs = read_pairs(path)
    data.validate_rows(pairs, seed)
    expected = {"checkpoint": data.sha256(checkpoint), "vocab": data.digest(data.core_vocabulary(seed)),
                "row_ids": data.digest(data.row_ids(pairs)), "pairs": data.sha256(path), "train": data.sha256(train_path)}
    if (receipt["state"], receipt["seed"], receipt["extractor"], receipt["sha256"]) != ("post", seed, 1, expected):
        raise ValueError("post-state construction receipt mismatch")
    train = read_pairs(train_path)
    if any(not np.array_equal(train[k], v) for k, v in data.train_shard(pairs).items()):
        raise ValueError("training shard mismatch")
    vocabulary = vocabulary_of(train)
    from jepa_play.core import split_words
    if any(word not in vocabulary for text in np.unique(pairs["sentences"]) for word in split_words(text)):
        raise ValueError("unknown held sentence word")
    return pairs, expected


def load_pairs(seed):
    return read_pairs(OUT / f"pairs_seed{seed}.npz")


# --- reading and scoring the sentences ---


def normalize_text(text):
    """Words and marks in order, spaced - so "a heart on the left." and its decoded form compare equal."""
    from jepa_play.core import split_words

    return " ".join(split_words(text))


def parse_pair(text, objects, sides):
    """(object id, side id) named by a generated sentence; -1 unless exactly one of each is named."""
    from jepa_play.core import split_words

    words = split_words(text.lower())
    named_objects = [objects.index(word) for word in words if word in objects]
    named_sides = [sides.index(word) for word in words if word in sides]
    return (named_objects[0] if len(named_objects) == 1 else -1, named_sides[0] if len(named_sides) == 1 else -1)


def score_cell(texts, truth_exact, truth_pairs, objects, sides, levels):
    """Shares for generated texts: exact sentence, parsed object / side / both, nothing readable.

    `both` counts level-2 rows only (None without any): elsewhere the truth can be (-1, -1), which unreadable
    output would "match".
    """
    pairs = np.array([parse_pair(text, objects, sides) for text in texts])
    right = pairs == np.asarray(truth_pairs)
    exact = [normalize_text(text) == normalize_text(want) for text, want in zip(texts, truth_exact)]
    two = np.asarray(levels) == 2
    return {"rows": len(texts), "level_2": int(two.sum()), "exact": float(np.mean(exact)),
            "object": float(right[:, 0].mean()), "side": float(right[:, 1].mean()),
            "both": float(right[two].all(1).mean()) if two.any() else None, "nothing": float((pairs == -1).any(1).mean())}


def swap_donors(rows, levels, sentences, truth, seed):
    """For every row a donor row of the same level with another sentence and another truth pair."""
    by_level = {level: rows[levels[rows] == level] for level in np.unique(levels[rows])}
    donors = np.empty(len(rows), int)
    rng = np.random.default_rng(seed + SWAP_RNG)
    for place, row in enumerate(rows):
        pool = by_level[levels[row]]
        others = pool[(sentences[pool] != sentences[row]) & (truth[pool] != truth[row]).any(1)]
        if len(others) == 0:
            raise ValueError(f"no donor for row {row}")
        donors[place] = rng.choice(others)
    return donors


def diagnostic_swaps(rows, levels, truth, sides, seed):
    """Separate same-cell level-2 interventions. Never replace or reweight the frozen pooled gate."""
    pool = rows[levels[rows] == 2]
    objects, places = truth[pool].T
    for kind in ("opposite_side", "both_differ"):
        rng = np.random.default_rng(seed + SWAP_RNG)
        recipients, donors = [], []
        for row in pool:
            obj, place = truth[row]
            if kind == "opposite_side":
                eligible = (objects == obj) & (places == sides.index(OPPOSITE[sides[place]]))
            else:
                eligible = (objects != obj) & (places != place)
            if eligible.any():
                recipients.append(row)
                donors.append(rng.choice(pool[eligible]))
        yield kind, np.asarray(recipients, int), np.asarray(donors, int)


def lazy_players(pairs, rows):
    """Two answers without understanding: the nearest training latent's sentence, and the commonest train sentence."""
    train = np.flatnonzero(pairs["group"] == "train")
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    nearest = train[(unit(pairs["latents"][rows]) @ unit(pairs["latents"][train]).T).argmax(1)]
    counts = {level: Counter(pairs["sentences"][train[pairs["level"][train] == level]].astype(str))
              for level in np.unique(pairs["level"][train])}
    # The constant control has no core latent. Its actual decision state is
    # the level's histogram, in training first-occurrence (tie-break) order.
    vocab = list(dict.fromkeys(pairs['sentences'][train].astype(str)))
    hist = {level: np.array([c[word] for word in vocab]) for level, c in counts.items()}
    levels = pairs['level'][rows]
    near = emit_sentences(pairs['sentences'][nearest], pairs['latents'][nearest], 'nearest', 'retrieval')
    common = emit_sentences((counts[level].most_common(1)[0][0] for level in levels),
                            (hist[level] for level in levels), 'level.counts', 'baseline')
    return {"nearest_train_latent": np.asarray(near, str), "commonest_train_sentence": np.asarray(common, str)}


# --- the cells ---


def run_cells(pairs, packs, seed, log=print, renderer="on", out=None):
    responses = Responses(renderer, pairs["latents"].shape[1], out)
    try:
        result = _cells(pairs, packs, seed, log, responses)
    finally:
        stream = responses.close()
    result["stream"] = stream
    return result


def _cells(pairs, packs, seed, log, responses):
    """All four cells for one seed. `packs` is {arm: pack} with encode() and speak(). Prints and returns the result."""
    objects, sides = pairs["objects"].astype(str).tolist(), pairs["sides"].astype(str).tolist()
    sentences = pairs["sentences"].astype(str)
    truth = np.stack([pairs["object"], pairs["side"]], 1)
    group, levels = pairs["group"], pairs["level"]
    result = {"seed": seed, "gates": {"swap_both_min": SWAP_BOTH_MIN, "swap_gap_min": SWAP_GAP_MIN}, "cells": {}}

    result["diagnostic_swaps"] = {}
    for cell_name in EVAL_CELLS:
        rows = np.flatnonzero(group == cell_name)
        if len(rows) == 0:
            log(f"\n== {cell_name}: no rows in this world, left out")
            continue
        scores = {}
        for arm in ARMS:  # cell (a): describe, each row with its own latent
            texts = responses.speak(packs[arm], packs[arm].encode(arm_texts(pairs, arm)[rows]),
                                    pairs["latents"][rows], cell_name, arm, rows, rows)
            scores[arm] = score_cell(texts, sentences[rows], truth[rows], objects, sides, levels[rows])
            scores[arm]["first_examples"] = list(texts[:3])
        for name, texts in lazy_players(pairs, rows).items():
            scores[name] = score_cell(texts, sentences[rows], truth[rows], objects, sides, levels[rows])
        donors = swap_donors(rows, levels, sentences, truth, seed)
        donor_latents = pairs["latents"][donors]
        for arm in ("mouth", "twin", "prompt_only"):  # cell (b): prompt of the row, latent of its donor
            texts = responses.speak(packs[arm], packs[arm].encode(arm_texts(pairs, arm)[rows]),
                                    donor_latents, f"{cell_name}/swap", arm, rows, donors)
            scores[f"swap_{arm}"] = score_cell(texts, sentences[donors], truth[donors], objects, sides, levels[donors])
            said = [parse_pair(text, objects, sides) for text in texts]
            # "names part of the prompt card" as in tiny_mouth: the output names the prompt row's object or side.
            scores[f"swap_{arm}"]["names_part_of_the_prompt_card"] = float(np.mean(
                [pair[0] == A[0] or pair[1] == A[1] for pair, A in zip(said, truth[rows])]))
            scores[f"swap_{arm}"]["first_examples"] = [
                {"prompt": str(arm_texts(pairs, arm)[rows[place]]), "row says": sentences[rows[place]], "latent of": sentences[donors[place]], "said": text}
                for place, text in enumerate(texts[:2])]
        result["cells"][cell_name] = scores
        diagnostics = result["diagnostic_swaps"][cell_name] = {}
        for kind, recipients, sources in diagnostic_swaps(rows, levels, truth, sides, seed):
            diagnostic = diagnostics[kind] = {"eligible_rows": len(recipients)}
            if not len(recipients):
                continue
            for arm, pack in packs.items():
                prompts = pack.encode(arm_texts(pairs, arm)[recipients])
                texts = responses.speak(pack, prompts, pairs["latents"][sources], f"{cell_name}/{kind}",
                                        arm, recipients, sources)
                diagnostic[arm] = score_cell(texts, sentences[sources], truth[sources], objects, sides, levels[sources])
        two = levels[rows] == 2
        log(f"\n== {cell_name}: {len(rows)} rows, {int(two.sum())} level-2 ==")
        for name, one in scores.items():
            both = "-" if one["both"] is None else f"{one['both']:.3f}"
            log(f"  {name}: exact {one['exact']:.3f} | object {one['object']:.3f} side {one['side']:.3f} "
                f"both {both} nothing {one['nothing']:.3f}")

    # the gates, on new_combination rows, exactly as frozen in the docstring
    rows = np.flatnonzero(group == "new_combination")
    if len(rows) == 0:
        log("\nGATE swap cell: no new_combination rows in this world, the gate decides nothing")
        result["gates"]["swap_cell_passed"] = None
        return result
    cell = result["cells"]["new_combination"]
    mouth_both, twin_both = cell["swap_mouth"]["both"], cell["swap_twin"]["both"]
    result["gates"]["swap_cell_passed"] = bool(mouth_both >= SWAP_BOTH_MIN and mouth_both - twin_both >= SWAP_GAP_MIN)
    log(f"\nGATE swap cell (new_combination): mouth swap_both {mouth_both:.3f} (>= {SWAP_BOTH_MIN}), "
        f"twin {twin_both:.3f}, gap {mouth_both - twin_both:.3f} (>= {SWAP_GAP_MIN}) "
        f"-> passed: {result['gates']['swap_cell_passed']}")

    # cell (d): empty and noisy latents behind real prompts of new_combination, reported not hidden
    pack = packs["mouth"]
    rows = rows[:D_PROBE_ROWS]
    prompts = pack.encode(arm_texts(pairs, "mouth")[rows])
    train = group == "train"
    mean, std = pairs["latents"][train].mean(0), pairs["latents"][train].std(0) + 1e-9
    eval_texts = set(sentences[np.isin(group, list(EVAL_CELLS))].tolist())
    rng = np.random.default_rng(seed + 4000)
    probes = {}
    latent_free = None  # set by the first probe, the zero latent
    commonest_truth = Counter(map(tuple, truth[rows].tolist())).most_common(1)[0][1] / len(rows)
    for name in ("zero", "train_mean", "noise_half", "noise_full"):
        if name == "zero":
            latents = np.zeros((len(rows), pairs["latents"].shape[1]), np.float32)
        elif name == "train_mean":
            latents = np.repeat(mean[None], len(rows), 0).astype(np.float32)
        else:
            strength = 0.5 if name == "noise_half" else 1.0
            latents = (mean + strength * std * rng.standard_normal((len(rows), pairs["latents"].shape[1]))).astype(np.float32)
        texts = responses.speak(pack, prompts, latents, name, "mouth", rows)
        said = np.array([parse_pair(text, objects, sides) for text in texts])
        eval_norm = {normalize_text(text) for text in eval_texts}
        if latent_free is None:
            latent_free = Counter(texts).most_common(1)[0][0]
        probes[name] = {
            "names_the_row_truth": float((said == truth[rows]).all(1).mean()),
            "row_truth_of_one_constant_answer": float(commonest_truth),
            "latent_free_output": latent_free,
            "equals_latent_free_output": float(np.mean([text == latent_free for text in texts])),
            "commonest": Counter(texts).most_common(6),
            "examples": list(texts[:D_EXAMPLES]),
            "names_an_object": float((said[:, 0] >= 0).mean()),
            "names_a_side": float((said[:, 1] >= 0).mean()),
            "matches_an_eval_sentence": float(np.mean([normalize_text(text) in eval_norm for text in texts])),
        }
        log(f"\n== cell (d) {name}: names an object {probes[name]['names_an_object']:.3f}, a side "
            f"{probes[name]['names_a_side']:.3f}, matches an eval sentence {probes[name]['matches_an_eval_sentence']:.3f}, "
            f"names the row's truth {probes[name]['names_the_row_truth']:.3f}, equals the latent-free output "
            f"{probes[name]['equals_latent_free_output']:.3f}")
        for text, count in probes[name]["commonest"]:
            log(f"    {count:4d} x {text!r}")
    result["empty_and_noisy_latents"] = probes
    return result


# --- the toy world, for plumbing and tests ---


TOY_OBJECTS = ["star", "ball", "ring", "heart", "house", "tree"]
TOY_SIDES = ["left", "right"]
TOY_CONFIG = dict(width=32, layers=2, heads=4, soft_tokens=2, prompt_length=21, sentence_length=10,
                  dropout=0.0, steps=150, batch=32, rate=3e-3)


def toy_pairs(seed):
    """A synthetic stand-in for the frozen core: one wording, latents that hold the answer.

    A scene puts object a and object b on opposite sides. The prompt asks where a is; the latent is one block
    per (object, side) of the scene plus noise, so it says the answer. One side per object is held out of
    training: those scenes are the new_combination cell. The plumbing is under test here, not the core.
    """
    rng = np.random.default_rng(seed)
    held_side = {i: TOY_SIDES[i % len(TOY_SIDES)] for i in rng.permutation(len(TOY_OBJECTS))}
    rows = []
    for a in range(len(TOY_OBJECTS)):
        for b in range(len(TOY_OBJECTS)):
            if a == b:
                continue
            for a_side in range(len(TOY_SIDES)):
                held = held_side[a] == TOY_SIDES[a_side] or held_side[b] == TOY_SIDES[1 - a_side]
                rows.append({"a": a, "b": b, "a_side": a_side, "group": "new_combination" if held else "train"})
    latent_table = {(i, side): rng.normal(size=8) * 2 for i in range(len(TOY_OBJECTS)) for side in range(len(TOY_SIDES))}
    latents = np.stack([np.concatenate([latent_table[(row["a"], row["a_side"])], latent_table[(row["b"], 1 - row["a_side"])]])
                        for row in rows]) + rng.normal(size=(len(rows), 16)) * 0.1
    texts = [f"the {TOY_OBJECTS[r['a']]} is on the {TOY_SIDES[r['a_side']]}, the {TOY_OBJECTS[r['b']]} is on the "
             f"{TOY_SIDES[1 - r['a_side']]}. where is the {TOY_OBJECTS[r['a']]}?" for r in rows]
    sentences = [f"the {TOY_OBJECTS[r['a']]} is on the {TOY_SIDES[r['a_side']]}." for r in rows]
    return {"texts": np.array(texts), "prompts": np.array([MOUTH_PROMPT] * len(rows)), "sentences": np.array(sentences), "group": np.array([r["group"] for r in rows]),
            "level": np.full(len(rows), 2), "object": np.array([r["a"] for r in rows]),
            "side": np.array([r["a_side"] for r in rows]),
            "objects": np.array(TOY_OBJECTS), "sides": np.array(TOY_SIDES), "latents": latents.astype(np.float32)}


def toy_run(arm, pairs, seed):
    """Train one toy arm in memory (no checkpointing), and return its pack."""
    import jax
    import jax.numpy as jnp

    from experiments.train_lm_mouth import encode_all

    vocabulary = vocabulary_of(pairs)
    config = lm_mouth.Config(vocab=len(vocabulary) + 4, latent_dim=pairs["latents"].shape[1], **TOY_CONFIG)
    if arm == "prompt_only":
        config = lm_mouth.Config(**{**{f: getattr(config, f) for f in config.__dataclass_fields__}, "soft_tokens": 0})
    data = encode_all(pairs, config, vocabulary, arm, seed)
    train = {key: jnp.asarray(value, jnp.float32) if key == "latents" else jnp.asarray(value)
             for key, value in training_rows(data, pairs).items()}
    params, state = lm_mouth.start(config, jax.random.key(seed), pairs["latents"][pairs["group"] == "train"])
    params, state, _ = lm_mouth.train_part(params, state, train, jax.random.key(seed + 1), 0, config, config.steps)
    model = lm_mouth.with_parameters(config, params, pairs["latents"][pairs["group"] == "train"])
    return LmMouthPack(config, model, vocabulary, f'toy.{arm}.seed{seed}')


def toy(seed=0, out=None, renderer="on"):
    """The four cells end to end on the toy world. Writes toy_honesty.json into `out` (default: a new temporary
    directory, never .data/); decides nothing."""
    pairs = toy_pairs(seed)
    packs = {arm: toy_run(arm, pairs, seed) for arm in ARMS}
    out = Path(out or tempfile.mkdtemp(prefix="lmouth_toy_"))
    out.mkdir(parents=True, exist_ok=True)
    result = run_cells(pairs, packs, seed, renderer=renderer, out=out)
    (out / "toy_honesty.json").write_text(json.dumps(result, indent=1, default=str))
    print(f"toy result: {out / 'toy_honesty.json'}")
    return result


def smoke(seed=SMOKE_SEED, preset="s5m", steps=2500, renderer="on"):
    """Post-state scoring only. No held file opens before all three training traces and identities pass."""
    root = OUT / "post"
    ready = {arm: require_ready(root / f"{arm}_seed{seed}", steps) for arm in ARMS}
    checkpoint = core_checkpoint(seed, "infonce")
    if checkpoint is None:
        raise SystemExit(f"no J08 checkpoint for seed {seed}; run experiments/tiny_core.py train first")
    print(f"smoke core: {public_path(checkpoint)}")
    packs = {arm: load_run(arm, seed, root, preset, steps, post=True) for arm in ARMS}
    pairs, hashes = verified_pairs(root, seed, checkpoint)
    result = run_cells(pairs, packs, seed, renderer=renderer, out=root)
    result.update(state="post", protocol=data.PROTOCOL, sha256=hashes, train_tail=ready)
    result["smoke_core"] = public_path(checkpoint)
    (root / f"honesty_seed{seed}_{renderer}.json").write_text(json.dumps(result, indent=1, default=str))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["smoke", "toy"], nargs="?", default=None)
    parser.add_argument("--mode", choices=["smoke", "toy"], help="same as the positional command")
    parser.add_argument("--out", type=Path, help="toy only: where toy_honesty.json goes")
    parser.add_argument("--smoke", action="store_true", help="the four cells on the smoke core (the brief's spelling)")
    parser.add_argument("--seed", type=int, default=SMOKE_SEED)
    parser.add_argument("--preset", choices=tuple(lm_mouth.PRESETS), default="s5m")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--renderer", choices=("off", "on", "blocked"), default="on")
    given = parser.parse_args()
    command = given.command or given.mode or ("smoke" if given.smoke else None)
    if command is None:
        parser.error("say `smoke` or `toy`, or pass --smoke")
    if command == "toy":
        toy(given.seed, given.out, given.renderer)
    else:
        smoke(given.seed, given.preset, given.steps, given.renderer)
