"""M5: one battery for every core. Scores any core checkpoint on the same cells with the same controls.

    JAX_PLATFORMS=cpu python -m experiments.battery --core tiny --arm infonce \
        --ckpt .checkpoints/tiny_core/infonce_seed{s}.eqx --solved .data/solved --seeds 0 1 2 3 4 --out battery.json
    python -m experiments.battery --core planted --plant end_facts --solved .data/solved
    python -m experiments.battery --core planted --plant perfect --solved .data/solved
    python -m experiments.battery --core compare --files control=battery-classes.json infonce=battery-infonce.json
    python -m experiments.battery --core scale --ckpt 'ckpts/64m_infonce_seed{s}/ckpt_00040000.npz' \
        --corpus '.data/ladder-corpus/seed{s}' --solved .data/solved --out battery-64m-infonce.json
    python -m experiments.battery --battery battery-l64m-infonce.json --against battery-lsmall-infonce.json \
        --twin battery-l64m-classes.json battery-lsmall-classes.json \
        --j08 battery-j08-infonce.json battery-j08-classes.json --out gate-g9.json
    python -m experiments.battery --core slim --solved .data/solved --out /tmp/stage/solved   # 1 MB staging copy for RO02

One row per eval split: the mean and the 95 % t interval over seeds, every control's score on the same cards, and the
paired difference against the strongest lazy reader. `battery.json` holds all of it. The cells are those of the J08
ladder (`experiments/tiny_core.py`), named as there, so a battery table can be laid beside the J08 table cell by cell.

THE RULES, written before any new core is scored (notes/results/battery-plan.md).

Cells. Every cell of the J08 ladder: `solved_toddler.cells_of` plus J08's sub-cells of the new pairs and the new sides.

Controls. Every control is a reader that answers every text of the seed, put through the same scoring as the core:
  word_bag       ridge from the question's words, order lost, fitted on the train cards of the level
  word_bag_kind  the same, fitted on the train cards of the level that ask the same kind of question (level 2)
  commonest      the commonest train answer of the level
  coin           a fair flip between the two objects of the scene (level 2 "on"); the other object, always right ("of")
  one_fact       level 3: the side of the fact about x. Right on two thirds of the cards.
  end_facts      level 3: the facts about x and about y, those between ignored. Solves a triple; about 90 % of the chains.
  average vector the mean train answer of the level, chosen by cosine among the answer vectors
The bar of a cell is the strongest lazy reader in each seed. As in J07's `BARS`, end_facts makes the bar only on the
longer chains: on a triple the two end facts are the whole task, so there the bar is one_fact.

A cell is won when the 95 % interval of (core - bar), paired by seed, lies above zero, lost when it lies below zero,
tied when no seed differs, and inconclusive otherwise. Inconclusive is reported apart from equal: "equal" would need an
equivalence test. On an "of" cell the coin is 100 %, so no core can be above the bar there: such a cell is a floor
(no loss against the small reference), marked `floor only` in the JSON.

The gate of G9 is `gate()`; its text is in notes/results/battery-plan.md, "The gate for G9".

Scale cores (`jepa_play/core_scale.py`) read the corpus of `experiments/ladder_corpus.py`. The corpus must hold exactly
the J08 training rows of the seed, and the checkpoint's sidecar must record that corpus's fingerprint. Answers are picked
against the targets the trainer scaled (`train_core_scale.answer_targets`), not J07's.

Teacher, data and host. The JSON names the teacher (J07's record), the arm, the checkpoint and what the host supplied.
It also holds, per cell, the paired difference of the core against every control (`core minus`).

The world corpus of M4 (`--core scale --corpus <world dir>`, meta.json version m4-world-*) has its own cells, bars,
paired rule and gate in `experiments/world_battery.py` (notes/results/world-plan.md, "Gate"); no `--solved` there.

The planted cores are for the tests: `end_facts` reads only the end facts and must tie the lazy bar; `perfect` reads
the cards and must score 100.
"""
import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import solved_toddler as j07
from experiments import tiny_core as j08
from jepa_play import core, solved
from jepa_play.cards.ladder import _partial_readers, make_ladder

SEEDS = [0, 1, 2, 3, 4]
T_95 = j07.T_95  # Student's t, 4 degrees of freedom
LAZY = ("word_bag", "word_bag_kind", "commonest", "coin", "one_fact", "end_facts")
CONTROLS = (*LAZY, "average vector")


def lazy_in(cell):
    """Which lazy readers make the bar of a cell. As J07's `BARS`: `end_facts` solves a triple completely, so it is
    no shortcut on a triple and is left out of the bar there; on longer chains it is the bar to beat."""
    if "test_longer" in cell:
        return LAZY
    return tuple(name for name in LAZY if name != "end_facts")


# --- the gate of G9, fixed in notes/results/battery-plan.md ---

GATE_ARM, GATE_TWIN, GATE_K = "infonce", "classes", 4
GATE_SIZE = {"width": 576, "depth": 15, "heads": 6, "state": 640}  # the s64m preset of core_scale
# The small reference: J08's width, depth and heads through the scaled trainer, as the 64M core is trained.
GATE_REFERENCE = {"width": 128, "depth": 4, "heads": 4, "state": 640}
GATE_DECIDING = "3 | test_longer"
GATE_FLOOR = ("2 | test_combination, new pair | on", "2 | test_combination, new object_side | on",
              "2 | test_combination, new pair | of", "2 | test_combination, new object_side | of",
              "3 | test_combination, new triple", "3 | test_longer", "2 | test_wording | of",
              "2 | test_wording | on", "3 | test_wording")  # floor and new form at once: a loss is a lost cell
GATE_NEW_FORMS = ("1 | test_wording", "2 | test_wording | on", "3 | test_wording")
GATE_CELLS = tuple(dict.fromkeys((GATE_DECIDING, *GATE_FLOOR, *GATE_NEW_FORMS)))

PASS, TEACHER_GAIN, PARAPHRASE = "pass", "teacher's gain, not size", "paraphrase, not recombination"
FAIL_LOST, FAIL_NO_GAIN = "fail: cells lost", "fail: no recombination gain"
INCONCLUSIVE, NO_VERDICT = "inconclusive", "no G9 verdict"


# The J08 main table, row by row, for a side-by-side with notes/results/tiny-core.md.
J08_MAIN = ("1 | test_wording", "2 | test_combination, new pair | on", "2 | test_combination, new pair | on | no leaning object",
            "2 | test_combination, new object_side | on", "2 | test_combination, new pair | of",
            "2 | test_combination, new object_side | of", "2 | test_wording | on", "2 | test_wording | of",
            "3 | test_combination, new triple", "3 | test_longer", "3 | test_wording")
DECIDING = tuple(j07.BARS)  # the four cells that decided J08


# --- the cards of one seed, and the cells ---


def use_data(solved_dir):
    """Point J07 and J08 at a data directory. The battery never depends on the working directory."""
    j07.OUT = Path(solved_dir)


def names_of(card, cards, seen=None):
    """The cell names of one card: J07's cells plus J08's sub-cells of the new pairs and the new sides. `seen` is
    (leaners, unseen places) of the whole ladder, computed once by `all_names`."""
    lean, unseen = seen if seen is not None else (j07.leaners(cards), j07.unseen_places(cards))
    names = list(j07.cells_of(card))
    if j07.NEW_PAIR in names:
        names.append(j08.WITH_LEANER if lean & j07.objects_of(card) else j08.NO_LEANER)
    if j07.NEW_SIDE in names:
        never = (card["answer"], card["recipe"][1][1]) in unseen
        names.append(f"{j07.NEW_SIDE} | " + ("answer never seen on that side" if never else "answer is the other object"))
    return names


def all_names(cards):
    """The cell names of every card, with the ladder-wide facts computed once."""
    seen = (j07.leaners(cards), j07.unseen_places(cards))
    return [names_of(card, cards, seen) for card in cards]


def table_of(seed):
    """J08's table of one seed: one row per question text, with J07's answer vectors, plus the cells."""
    table = dict(j08.make_rows(seed))
    cards, names = table["cards"], all_names(table["cards"])
    cells = {}
    for card, rows in rows_by_card(table).items():
        for name in names[card]:
            cells.setdefault(name, []).extend(rows)
    table["cells"] = {name: np.array(places, int) for name, places in sorted(cells.items())}
    return table


def rows_by_card(table):
    """{card: rows of its question texts}."""
    out = {}
    for row, card in enumerate(table["card"]):
        out.setdefault(int(card), []).append(row)
    return {card: np.array(places, int) for card, places in out.items()}


def lazy_of_cell(name, cards):
    """The lazy players of one cell exactly as J08's `measure` computed them (J07's `lazy_of`), for the check that
    the battery's own readers give J08's numbers."""
    if name in (j08.NO_LEANER, j08.WITH_LEANER) or name.startswith(j07.NEW_SIDE + " |"):
        seen = (j07.leaners(cards), j07.unseen_places(cards))  # once: per card this is quadratic
        kept = [c for c in cards if (c["level"] == 2 and c["split"] == "train") or name in names_of(c, cards, seen)]
        parent = j07.NEW_PAIR if name.startswith(j07.NEW_PAIR) else j07.NEW_SIDE
        return j07.lazy_of(parent, kept)
    return j07.lazy_of(name, cards)


# --- controls: every one answers every text, like a core ---


def _bag(text):
    return Counter(re.findall(r"[a-z]+", text))


def _bag_rows(texts, vocabulary):
    column = {word: i for i, word in enumerate(vocabulary)}
    x = np.zeros((len(texts), 2 * len(column) + 1))
    x[:, -1] = 1
    for row, text in enumerate(texts):
        for word, count in _bag(text).items():
            if word in column:
                x[row, column[word]], x[row, len(column) + column[word]] = 1, count > 1
    return x


class BagReader:
    """J07's word_bag: a ridge line from the question's words (order lost) to the answer, fitted on some cards.
    Answers every text of a card, one answer per text, as `lazy_scores` scores it. The vocabulary is that of the
    fitted texts, as in `lazy_scores`; an unknown word is ignored."""

    def __init__(self, fitted):
        texts = [text for card in fitted for text in card["questions"]]
        answers = [card["answer"] for card in fitted for _ in card["questions"]]
        self.vocabulary = sorted(set().union(*(_bag(text) for text in texts)))
        self.names = sorted(set(answers))
        x, y = _bag_rows(texts, self.vocabulary), np.array([[a == n for n in self.names] for a in answers], float)
        self.weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)

    def __call__(self, cards):
        """One answer per text of each card, as a list per card. All texts of all cards are featurised at once."""
        lengths = [len(card["questions"]) for card in cards]
        guesses = (_bag_rows([t for card in cards for t in card["questions"]], self.vocabulary) @ self.weights).argmax(1)
        return [[self.names[g] for g in part] for part in np.split(guesses, np.cumsum(lengths)[:-1])]


def lazy_readers(cards, level):
    """{split: {reader: {card index in `cards`: one answer per text}}}. Fitted as J07's `lazy_scores` fits: on the
    train cards of the level (and for `word_bag_kind` on those of the same question kind); on `train`, in place."""
    of_level = [i for i, card in enumerate(cards) if card["level"] == level]
    train = [i for i in of_level if cards[i]["split"] == "train"]
    out = {}
    for split in sorted({cards[i]["split"] for i in of_level}):
        here = [i for i in of_level if cards[i]["split"] == split]
        fitted = here if split == "train" else train
        bag = BagReader([cards[i] for i in fitted])
        commonest = Counter(cards[i]["answer"] for i in fitted for _ in cards[i]["questions"]).most_common(1)[0][0]
        one = {"word_bag": dict(zip(here, bag([cards[i] for i in here]))),
               "commonest": {i: [commonest] * len(cards[i]["questions"]) for i in here}}
        if level == 2:
            kind = cards[here[0]]["recipe"][1][0]
            same_kind = BagReader([cards[i] for i in fitted if cards[i]["recipe"][1][0] == kind])
            one["word_bag_kind"] = dict(zip(here, same_kind([cards[i] for i in here])))
        if level == 3:
            one["one_fact"] = {i: [_partial_readers(cards[i])[0]] * len(cards[i]["questions"]) for i in here}
            one["end_facts"] = {i: [_partial_readers(cards[i])[1]] * len(cards[i]["questions"]) for i in here}
        out[split] = one
    return out


def coin_answer(card):
    """The coin, in expectation, as a per-text score: a fair flip between the two objects of a level 2 scene scores
    one half on every text whose right answer is one of the two. For 'of' the other object than the one asked about
    is always right, so it scores one. Returned as {text: score}; `control_scores` sums it like any reader."""
    objects = sorted(j07.objects_of(card))
    if card["recipe"][1][0] == "of":
        return 1.0
    return 0.5 if card["answer"] in objects else 0.0


def control_scores(cards, table):
    """{control: {card index: per-text score}} for the controls that are scored, not answered: the coin."""
    return {"coin": {i: [coin_answer(c)] * len(c["questions"]) for i, c in enumerate(cards) if c["level"] == 2}}


def average_vector_answer(table):
    """J07's average vector: the mean train answer vector of the level, one vote per train card, chosen by cosine
    among the answer vectors (`solved.choose`, centred by J07's mean answer)."""
    right, truth, train = table["answer_id"], np.asarray(table["answer_vectors"], float), table["train"]
    rows = np.flatnonzero(train)
    first = rows[np.unique(table["card"][rows], return_index=True)[1]]  # one row per train card
    level, average = table["level"], np.zeros((len(right), truth.shape[1]))
    for one in np.unique(level):
        average[level == one] = truth[right[first[level[first] == one]]].mean(0)
    return solved.choose(average, truth, np.asarray(table["mean"], float))


def control_answers(cards, table):
    """{control: per-text answer ids (int, -1 where undefined) or per-text scores (float, NaN where undefined)}.
    Every control on the same cards as the core."""
    by_card = rows_by_card(table)
    out = {name: np.full(len(table["answer_id"]), -1) for name in LAZY}
    for level in (1, 2, 3):
        for split, one in lazy_readers(cards, level).items():
            for name, answers in one.items():
                for card, per_text in answers.items():
                    out[name][by_card[card]] = [table["answers"].index(a) for a in per_text]
    out["coin"] = np.full(len(table["answer_id"]), np.nan)
    for card, per_text in control_scores(cards, table)["coin"].items():
        out["coin"][by_card[card]] = per_text
    out["average vector"] = average_vector_answer(table)
    return out


# --- a core ---


def core_answers(kind, ckpt, arm, plant, table, cards):
    """{K: answer id or -1 per question text}. A saved tiny core at K = 1, 2, 4, 8; a planted reader at K = 4."""
    right = table["answer_id"]
    if kind == "planted":
        if plant == "perfect":
            return {4: right.copy()}
        picked = right.copy()  # levels 1 and 2 are not the test of a reader of the end facts: it is given the answer
        by_card = rows_by_card(table)
        for split, one in lazy_readers(cards, 3).items():
            for card, per_text in one["end_facts"].items():
                picked[by_card[card]] = [table["answers"].index(a) for a in per_text]
        return {4: picked}
    import equinox as eqx
    import jax

    config = j08.config_of(arm)
    _, vocabulary, _ = j08.training_data(table)
    numbers = core.encode_words(table["texts"], vocabulary, j08.FULL_LENGTH)
    params = eqx.tree_deserialise_leaves(ckpt, core.start(config, jax.random.key(0))[0])
    model = core.with_parameters(config, params)
    outputs = core.run_core(model, numbers, (1, 2, 4, 8))[1]
    targets = core.scaled_targets(table["answer_vectors"], table["mean"])[0]
    return {k: j08.pick(np.asarray(v), targets, arm).astype(int) for k, v in outputs.items()}


# --- a scale core ---


def check_corpus(data, table, seed):
    """The corpus is the J08 training data of this seed: the same rows, texts, answers and teacher vectors."""
    from experiments import ladder_corpus

    train, rows = data["splits"]["train"], np.flatnonzero(table["train"])
    vocab = ladder_corpus.training_vocabulary(table)
    problems = []
    if data["meta"].get("seed") != seed:
        problems.append(f"meta.json says seed {data['meta'].get('seed')}")
    if data["vocab"] != vocab:
        problems.append("vocab.json is not the training vocabulary")
    if data["answers"] != table["answers"]:
        problems.append("answers.json differs")
    elif not np.array_equal(train["tokens"], ladder_corpus.encode([table["texts"][i] for i in rows], vocab, j08.TRAIN_LENGTH)):
        problems.append("the training texts differ")
    elif not np.array_equal(train["answer_id"], table["answer_id"][rows]):
        problems.append("the training answers differ")
    elif not np.allclose(train["answer_vec"], np.asarray(table["answer_vectors"], np.float32)[table["answer_id"][rows]]):
        problems.append("the teacher vectors differ")
    if problems:
        raise ValueError(f"the corpus is not J08's training data of seed {seed}: " + "; ".join(problems))
    ladder_corpus.check_leakage(table)


def load_scale(ckpt, seed):
    """(model, config, sidecar) of one `ckpt_<step>.npz` of the scale trainer, parameters only."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    from jepa_play import core_scale

    ckpt = Path(ckpt)
    meta = json.loads(ckpt.with_suffix(".json").read_text())
    if meta["seed"] != seed:
        raise ValueError(f"{ckpt} was trained with seed {meta['seed']}, this is seed {seed}")
    config = core_scale.Config(**meta["config"])
    fresh = eqx.filter(core_scale.Core(config, jax.random.key(0)), eqx.is_inexact_array)
    leaves, tree = jax.tree_util.tree_flatten(fresh)
    with np.load(ckpt) as file:
        saved = [jnp.asarray(file[f"p{i}"]) for i in range(len(leaves))]
    if [x.shape for x in saved] != [x.shape for x in leaves]:
        raise ValueError(f"{ckpt}: the parameters do not have the shapes of its config")
    return core_scale.with_parameters(config, jax.tree_util.tree_unflatten(tree, saved)), config, meta


def scale_outputs(model, tokens, steps, chunk=512):
    """{K: head output [texts, d]} of a scale core for text questions, the encoder run once. The same numbers as
    `core_scale.run(..., thinking=K)`: one predictor block, K passes."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    picture = jnp.zeros(model.pic_norm.shape, jnp.float32)

    @eqx.filter_jit
    def forward(model, part):
        def one(text):
            state = model.encode(text, picture, jnp.bool_(False))
            return jax.vmap(model.answer)(model.think(state, max(steps))[jnp.array(steps) - 1])

        return jax.vmap(one)(part)

    out = []
    for i in range(0, len(tokens), chunk):
        part = tokens[i : i + chunk]
        filled = np.concatenate([part, np.zeros((chunk - len(part), part.shape[1]), part.dtype)])
        out.append(np.asarray(forward(model, jnp.asarray(filled)))[: len(part)])
    out = np.concatenate(out)
    return {k: out[:, i] for i, k in enumerate(steps)}


def scale_answers(ckpt, corpus, table, seed):
    """({K: answer id or -1 per question text}, the facts of the run) of one scale checkpoint."""
    from experiments import ladder_corpus, train_core_scale as trainer
    from jepa_play import core_scale

    if getattr(core_scale, "UNK", None) != ladder_corpus.UNK:
        raise ValueError("this core_scale does not blank the corpus's <unk> (3): it would read an untrained word vector")
    data = trainer.load_corpus(corpus, core_scale.SLOTS)  # opens train only
    check_corpus(data, table, seed)
    model, config, meta = load_scale(ckpt, seed)
    fingerprint = trainer.fingerprint(corpus)
    if meta.get("fingerprint") != fingerprint:
        raise ValueError(f"{ckpt} does not record {corpus} as the data it was trained on")
    tokens = ladder_corpus.encode(table["texts"], data["vocab"], j08.FULL_LENGTH)
    targets = None if config.arm == j08.CONTROL else trainer.answer_targets(data)[0]
    outputs = scale_outputs(model, tokens, (1, 2, 4, 8))
    picked = {k: j08.pick(v, targets, config.arm).astype(int) for k, v in outputs.items()}
    facts = {"arm": config.arm, "config": meta["config"], "parameters": core_scale.param_count(config),
             "step": meta["step"], "final step": meta["step"] == config.steps, "batch": meta.get("batch"),
             "corpus fingerprint": fingerprint}
    return picked, facts


# --- scoring ---


def score(picked, cells, right, answers):
    """{cell: top1, texts, what was answered}. `picked` is answer ids (int; -1 = no answer) or per-text scores
    (float; NaN = undefined). A player that did not answer every text of a cell gets None there: a control need not
    be defined for every cell (the coin is a level 2 reader)."""
    picked = np.asarray(picked)
    per_text = picked.dtype.kind == "f"
    out = {}
    for cell, rows in cells.items():
        here = picked[rows]
        if (np.isnan(here) if per_text else (here < 0)).any():
            out[cell] = None
            continue
        hits = here if per_text else here == right[rows]
        entry = {"top1": float(np.mean(hits)), "texts": int(len(rows))}
        if not per_text:
            given = Counter(here.tolist())
            entry["given"] = {answers[a] if a >= 0 else "(tie)": n / len(rows) for a, n in given.most_common(4)}
        out[cell] = entry
    return out


def defined(one, cell):
    """The scores of a cell in every seed, or None if the player is not defined in every seed."""
    values = [s[cell]["top1"] if s[cell] is not None else None for s in one]
    return None if None in values else values


def interval(values):
    """Mean and 95 % t interval over the seeds. With one seed there is no interval: low = high = mean, and `seeds`
    says so. The gate needs five."""
    values = np.asarray(values, float)
    if len(values) > 1:
        half = T_95 * values.std(ddof=1) / np.sqrt(len(values))
    else:
        half = 0.0
    return {"mean": float(values.mean()), "low": float(values.mean() - half), "high": float(values.mean() + half),
            "seeds": values.tolist()}


def verdict(seeds):
    """Won: the 95 % interval of (core - bar) over seeds lies above zero. Lost: below zero. Tied: no difference on
    any seed. Otherwise inconclusive, which is not equal: "equal" would need an equivalence test. With one seed the
    interval is a point, so the verdict is the sign of the gap; it is provisional and `seeds` shows its length."""
    one = interval(seeds)
    if one["low"] > 0:
        return "won"
    if one["high"] < 0:
        return "lost"
    if all(s == 0 for s in seeds):
        return "tied"
    return "inconclusive"


# --- the battery ---


_PLANTED = {}  # (data directory, seed, plant) -> run; the planted readers are slow to fit, so they are shared


def one_seed(seed, kind, ckpt, arm, plant, corpus=None):
    """The cells, the core's answers for every K and the controls' answers of one seed."""
    key = (str(j07.OUT), seed, plant)
    if kind == "planted" and key in _PLANTED:
        return _PLANTED[key]
    table = table_of(seed)
    cards = table["cards"]
    run = {
        "seed": seed, "cards": cards, "cells": table["cells"], "right": table["answer_id"], "answers": table["answers"],
        "texts": table["texts"],
        "controls": control_answers(cards, table),
    }
    if kind == "scale":
        run["core"], run["facts"] = scale_answers(ckpt, corpus, table, seed)
    else:
        run["core"] = core_answers(kind, ckpt, arm, plant, table, cards)
    if kind == "planted":
        _PLANTED[key] = run
    return run


def battery(kind, ckpt, arm, plant, seeds, k=4, corpus=None, ready_manifest=None, comparisons=()):
    """One row per cell: the mean and interval of the core, every control, the bar and the paired gap over seeds.
    `ckpt` has `{s}` in it for the seed, as in J08's `<arm>_seed<s>.eqx`; for a scale core `corpus` has it too.
    A seed without a checkpoint is left out and listed under `missing seeds`; then there is no G9 verdict."""
    if ready_manifest is not None:
        from jepa_play.readiness import preflight
        if kind != "scale":
            raise ValueError("--ready-manifest requires --core scale")
        binding = preflight(ready_manifest, "ladder", ckpt, corpus, seeds, arm, k, SEEDS,
                            {"new": GATE_SIZE, "reference": GATE_REFERENCE}, comparisons)
    missing = [] if ckpt is None else [s for s in seeds if not Path(ckpt.format(s=s)).exists()]
    seeds = [s for s in seeds if s not in missing]
    if not seeds:
        raise FileNotFoundError(f"no checkpoint of any seed: {ckpt}")
    runs = [one_seed(seed, kind, None if ckpt is None else Path(ckpt.format(s=seed)), arm, plant,
                     None if corpus is None else corpus.format(s=seed)) for seed in seeds]
    facts = [run.get("facts") for run in runs]
    if kind == "scale":
        if arm is not None and any(f["arm"] != arm for f in facts):
            raise ValueError(f"--arm {arm}, but the checkpoints are {sorted({f['arm'] for f in facts})}")
        if any(f["config"] != facts[0]["config"] for f in facts):
            raise ValueError("the seeds do not have the same config")
        if any(f["batch"] != facts[0]["batch"] for f in facts):
            raise ValueError("the seeds were not trained with the same batch")
        arm = facts[0]["arm"]
    cells = runs[0]["cells"]
    for run in runs[1:]:
        if list(run["cells"]) != list(cells):
            raise ValueError("the seeds do not have the same cells")
    player = f"core, K={k}"
    scores = [{**{f"core, K={kk}": score(p, r["cells"], r["right"], r["answers"]) for kk, p in r["core"].items()},
               **{name: score(p, r["cells"], r["right"], r["answers"]) for name, p in r["controls"].items()}} for r in runs]
    rows = {}
    for cell in cells:
        mine = defined([s[player] for s in scores], cell)
        in_bar = lazy_in(cell)
        lazy = [{name: s[name][cell]["top1"] for name in in_bar if s[name][cell] is not None} for s in scores]
        best = [max(l, key=l.get) for l in lazy]  # the strongest lazy reader of each seed
        bars = [l[name] for l, name in zip(lazy, best)]
        rows[cell] = {
            "texts": scores[0][player][cell]["texts"], "core": interval(mine), "bar": interval(bars),
            "strongest lazy": best, "core minus lazy": interval(np.subtract(mine, bars)),
            "verdict": verdict(np.subtract(mine, bars).tolist()),
            "given": scores[0][player][cell]["given"],
            "controls": {name: (None if defined([s[name] for s in scores], cell) is None else interval(defined([s[name] for s in scores], cell)))
                         for name in (*CONTROLS, *(f"core, K={kk}" for kk in sorted(runs[0]["core"]) if kk != k))},
            "core minus": {name: (None if defined([s[name] for s in scores], cell) is None
                                  else interval(np.subtract(mine, defined([s[name] for s in scores], cell))))
                           for name in CONTROLS},  # paired by seed, every control
            "lazy by seed": lazy,
            "floor only": cell.endswith("| of"),  # the coin is 100 %: never above the bar
        }
    supplied = ["the teacher's answer vectors (J07 predictions_seed<s>.npz; the teacher's name under `teacher`)",
                "the card code make_ladder(seed), its cells and its lazy readers (J07, J08)"]
    if kind == "scale":
        supplied += ["the corpus of experiments/ladder_corpus.py: J08's training rows and vocabulary",
                     "the targets scaled by the trainer and the training configuration (M1)"]
        config, parameters = facts[0]["config"], facts[0]["parameters"]
    else:
        supplied += ["the vocabulary of the training texts", "the core's training configuration (J08)"]
        config = None if kind != "tiny" else asdict(j08.config_of(arm))
        parameters = None if kind != "tiny" else count_parameters(arm)
    return {
        **({"readiness": binding} if ready_manifest is not None else {}),
        "core": kind, "arm": arm, "plant": plant, "checkpoint": ckpt, "seeds": list(seeds), "player": player,
        "missing seeds": missing,
        # J08 saves only the last step of its budget; a scale checkpoint carries its step.
        "final step": [f["final step"] for f in facts] if kind == "scale" else [kind == "tiny"] * len(seeds),
        "corpus": corpus, "corpus fingerprints": [f["corpus fingerprint"] for f in facts] if kind == "scale" else None,
        "teacher": teacher_record(), "parameters": parameters, "config": config,
        "batch": facts[0]["batch"] if kind == "scale" else None,
        "host supplied": supplied,
        "cells": rows, "deciding cells": list(DECIDING),
        "won": [c for c, r in rows.items() if r["verdict"] == "won"],
        "lost": [c for c, r in rows.items() if r["verdict"] == "lost"],
        "tied": [c for c, r in rows.items() if r["verdict"] == "tied"],
        "inconclusive": [c for c, r in rows.items() if r["verdict"] == "inconclusive"],
        "per seed": [{"seed": r["seed"], "scores": s} for r, s in zip(runs, scores)],
    }


def teacher_record():
    try:
        return json.loads((j07.OUT / "measures_seed0.json").read_text()).get("teacher")
    except (OSError, AttributeError):
        return None


def count_parameters(arm):
    import jax
    config = j08.config_of(arm)
    return core.count_parameters(core.with_parameters(config, core.start(config, jax.random.key(0))[0]))


def pct(one):
    return f"{100 * one['mean']:5.1f} ({100 * one['low']:5.1f} to {100 * one['high']:5.1f})"


def print_table(result):
    if result["missing seeds"] or result["seeds"] != SEEDS:
        print(f"{NO_VERDICT}: seeds {result['seeds']} of {SEEDS} were scored, missing checkpoints of {result['missing seeds']}")
    print(f"core {result['core']} arm {result['arm']} plant {result['plant']} seeds {result['seeds']} parameters {result['parameters']}")
    print(f"teacher {result['teacher']}")
    print(f"{'cell':58} {'core':22} {'bar':22} {'core - lazy':22} verdict      strongest lazy")
    for cell, row in result["cells"].items():
        print(f"{cell[:58]:58} {pct(row['core']):22} {pct(row['bar']):22} {pct(row['core minus lazy']):22} "
              f"{row['verdict']:12} {', '.join(sorted(set(row['strongest lazy'])))}")
    print("\nthe J08 main table rows, for a side by side with notes/results/tiny-core.md:")
    for cell in J08_MAIN:
        row = result["cells"][cell]
        print(f"  {cell[:56]:56} core {100 * row['core']['mean']:5.1f}, bar {100 * row['bar']['mean']:5.1f} "
              f"({', '.join(sorted(set(row['strongest lazy'])))}), {row['verdict']}")
    print("\ncontrols, mean over seeds (None: not defined for the cell):")
    for cell, row in result["cells"].items():
        shown = [f"{name} {'None' if one is None else format(100 * one['mean'], '.1f')}" for name, one in row["controls"].items()]
        print(f"  {cell[:56]:56} " + ", ".join(shown))
    for name in ("won", "lost", "tied", "inconclusive"):
        print(f"{name}: {result.get(name)}")


def compare(files, player_k=4):
    """Several batteries on the same seeds side by side, with the paired differences between their cores.
    `files`: {name: battery.json}. The first is the reference every other is compared against."""
    batteries = {name: json.loads(Path(f).read_text()) for name, f in files.items()}
    names = list(batteries)
    reference = batteries[names[0]]
    seeds = reference["seeds"]
    for name in names[1:]:
        if batteries[name]["seeds"] != seeds or list(batteries[name]["cells"]) != list(reference["cells"]):
            raise ValueError(f"{name} was run on other seeds or cells")
    rows = {}
    for cell, ref in reference["cells"].items():
        row = {"core": {name: batteries[name]["cells"][cell]["core"]["mean"] for name in names},
               "bar": ref["bar"]["mean"], "strongest lazy": sorted(set(ref["strongest lazy"])),
               "verdict": {name: batteries[name]["cells"][cell]["verdict"] for name in names}}
        row["paired"] = {}
        for name in names[1:]:
            theirs = [next(s["scores"][f"core, K={player_k}"][cell]["top1"] for s in batteries[name]["per seed"] if s["seed"] == seed) for seed in seeds]
            here = [next(s["scores"][f"core, K={player_k}"][cell]["top1"] for s in reference["per seed"] if s["seed"] == seed) for seed in seeds]
            row["paired"][name] = interval(np.subtract(theirs, here))
        rows[cell] = row
    return {"batteries": names, "seeds": seeds, "teacher": reference["teacher"], "cells": rows}


def print_compare(table):
    names = table["batteries"]
    print(f"{'cell':58} " + " ".join(f"{n:>10}" for n in names) + f" {'bar':>6}  verdicts | paired against {names[0]}")
    for cell, row in table["cells"].items():
        print(f"{cell[:58]:58} " + " ".join(f"{100 * row['core'][n]:10.1f}" for n in names) + f" {100 * row['bar']:6.1f}  "
              + " ".join(row["verdict"][n][:4] for n in names) + " | "
              + ", ".join(f"{n} {100 * g['mean']:.1f} ({100 * g['low']:.1f} to {100 * g['high']:.1f})" for n, g in row["paired"].items()))


# --- the gate of G9 ---


def _by_seed(result, cell):
    """{seed: the core's top-1 at the deciding K}."""
    return {one["seed"]: one["scores"][f"core, K={GATE_K}"][cell]["top1"] for one in result["per seed"]}


def _difference(new, ref, cell):
    """The paired interval of new - ref over the seeds both have, with its verdict; None without a common seed."""
    a, b = _by_seed(new, cell), _by_seed(ref, cell)
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return None
    values = [a[s] - b[s] for s in seeds]
    return {**interval(values), "verdict": verdict(values)}


def gate_blockers(batteries):
    """Why there is no verdict. `batteries`: {role: battery or None} for new, reference, new twin, reference twin."""
    out = [f"the {role} battery is missing" for role, b in batteries.items() if b is None]
    have = {role: b for role, b in batteries.items() if b is not None}
    for role, b in have.items():
        new, twin = role.startswith("new"), role.endswith("twin")
        if b["seeds"] != SEEDS or b.get("missing seeds"):
            out.append(f"{role}: seeds {b['seeds']}, five are needed (missing checkpoints: {b.get('missing seeds', [])})")
        if b["arm"] != (GATE_TWIN if twin else GATE_ARM):
            out.append(f"{role}: arm {b['arm']}, the gate is decided for {GATE_TWIN if twin else GATE_ARM}")
        if b["core"] != "scale":
            out.append(f"{role}: a {b['core']} core, the gate compares a 64M scale core with a small one trained the same way")
        else:
            wanted = GATE_SIZE if new else GATE_REFERENCE
            size = {name: (b["config"] or {}).get(name) for name in wanted}
            if size != wanted:
                out.append(f"{role}: {b['parameters']} parameters ({size}), the gate asks for "
                           + ("the s64m preset" if new else f"the small reference {GATE_REFERENCE}"))
            if (b["config"] or {}).get("thinking") != GATE_K:
                out.append(f"{role}: not trained with K = {GATE_K}")
        if b["player"] != f"core, K={GATE_K}":
            out.append(f"{role}: decided at {b['player']}, not at K = {GATE_K}")
        if not all(b.get("final step", [False])):
            out.append(f"{role}: a checkpoint is not the last step of its budget")
    if len(have) > 1:
        first = next(iter(have.values()))
        if any((b["teacher"] or {}).get("revision") != (first["teacher"] or {}).get("revision") for b in have.values()):
            out.append("the batteries name different teachers")
        if any(list(b["cells"]) != list(first["cells"]) for b in have.values()):
            out.append("the batteries have different cells")
        elif any(b["cells"][c]["bar"]["seeds"] != first["cells"][c]["bar"]["seeds"]
                 for b in have.values() for c in GATE_CELLS if b["seeds"] == first["seeds"]):
            out.append("the batteries have different bars: not the same cards")
    # one budget and one corpus per seed for all four: only width and depth (and the loss of a twin) differ
    scale = {role: b for role, b in have.items() if b["core"] == "scale"}
    if "new" in scale:
        a = scale["new"]
        for role, b in scale.items():
            for name, mine, theirs in (("steps", (a["config"] or {}).get("steps"), (b["config"] or {}).get("steps")),
                                       ("batch", a.get("batch"), b.get("batch"))):
                if mine != theirs or theirs is None:
                    out.append(f"{role}: another budget, {name} {theirs} against {mine} of the 64M core")
            if a.get("corpus fingerprints") != b.get("corpus fingerprints"):
                out.append(f"{role}: trained on another corpus than the 64M core")
    return out


def outcome_of(lost, gain, above, twin, paraphrase):
    """The one rule. `gain`: 64M - small on the deciding cell; `above`: 64M - bar there; `twin`: the same as `gain`
    without a teacher; all three are verdicts ("won", "lost", "tied", "inconclusive"). `lost`: floor cells lost.
    `paraphrase`: new-form cells gained."""
    if lost:
        return FAIL_LOST
    if gain == "won" and above == "won":
        return PASS if twin == "won" else TEACHER_GAIN
    if paraphrase:
        return PARAPHRASE
    if gain in ("won", "inconclusive") and above in ("won", "inconclusive"):
        return INCONCLUSIVE
    return FAIL_NO_GAIN


def gate(new, reference, new_twin=None, reference_twin=None):
    """The G9 verdict of a 64M battery against the small reference's, with the twins trained without a teacher. Arguments
    are battery dicts or None. Without everything it needs the outcome is "no G9 verdict", with the reasons; the
    paired differences are still computed where the cells allow it."""
    batteries = {"new": new, "reference": reference, "new twin": new_twin, "reference twin": reference_twin}
    blockers = gate_blockers(batteries)
    cells, twin = {}, {}
    if new is not None and reference is not None and list(new["cells"]) == list(reference["cells"]):
        for cell in new["cells"]:
            one = _difference(new, reference, cell)
            if one is not None:
                roles = [name for name, some in (("deciding", (GATE_DECIDING,)), ("floor", GATE_FLOOR),
                                                 ("new form", GATE_NEW_FORMS)) if cell in some]
                cells[cell] = {"difference": one, "roles": roles}
    if new_twin is not None and reference_twin is not None and list(new_twin["cells"]) == list(reference_twin["cells"]):
        twin = _difference(new_twin, reference_twin, GATE_DECIDING) or {}
    out = {"outcome": NO_VERDICT, "why": blockers, "cells": cells, "twin on the deciding cell": twin or None,
           "64M minus bar on the deciding cell": None, "lost": [], "paraphrase cells": [], "wide": []}
    if blockers:
        return out
    mine, bars = _by_seed(new, GATE_DECIDING), new["cells"][GATE_DECIDING]["bar"]["seeds"]
    values = [mine[s] - bar for s, bar in zip(new["seeds"], bars)]
    above = {**interval(values), "verdict": verdict(values)}
    gain = cells[GATE_DECIDING]["difference"]
    lost = [c for c in GATE_FLOOR if cells[c]["difference"]["verdict"] == "lost"]
    paraphrase = [c for c in GATE_NEW_FORMS if cells[c]["difference"]["verdict"] == "won"]
    out["outcome"] = outcome_of(lost, gain["verdict"], above["verdict"], twin["verdict"], paraphrase)
    out.update({"64M minus bar on the deciding cell": above, "lost": lost, "paraphrase cells": paraphrase,
                "wide": [name for name, one in (("64M - small", gain), ("64M - bar", above), ("twins", twin))
                         if one["verdict"] == "inconclusive"]})
    return out


def against_j08(new, others):
    """The paired differences of the 64M core against J08's cores (J08's own recipe). For information: decides
    nothing, so it is computed apart from `gate()`. `others`: {path: battery or None}."""
    out = {}
    for path, other in others.items():
        if other is None or list(new["cells"]) != list(other["cells"]):
            out[path] = None
            continue
        cells = {cell: _difference(new, other, cell) for cell in GATE_CELLS if cell in new["cells"]}
        out[path] = {"arm": other["arm"], "parameters": other["parameters"],
                     "cells": {cell: one for cell, one in cells.items() if one is not None}}
    return out


def print_j08(table):
    for path, one in table.items():
        print(f"\n64M against J08's core in {path}: for information; decides nothing")
        if one is None:
            print("  not compared: the file is missing or has other cells")
            continue
        print(f"  arm {one['arm']}, {one['parameters']} parameters, trained as J08 trained it")
        for cell, row in one["cells"].items():
            print(f"  {cell[:56]:56} {pct(row):28} {row['verdict']}")


def print_gate(result):
    """The first line is the verdict."""
    detail = result["why"] or result["lost"] or result["paraphrase cells"]
    print(f"G9: {result['outcome']}" + (f" ({'; '.join(detail)})" if detail else ""))
    print(f"{'named cell':58} {'64M - small, points (95 %)':28} verdict      role")
    for cell in GATE_CELLS:
        if cell in result["cells"]:
            row = result["cells"][cell]
            print(f"{cell[:58]:58} {pct(row['difference']):28} {row['difference']['verdict']:12} {', '.join(row['roles'])}")
    for name in ("64M minus bar on the deciding cell", "twin on the deciding cell"):
        one = result[name]
        if one:
            print(f"{name}: {pct(one)} {one['verdict']}")
    if result["wide"]:
        print("intervals that include zero: " + ", ".join(result["wide"]))
    if result.get("j08 (for information; decides nothing)"):
        print_j08(result["j08 (for information; decides nothing)"])


def read_battery(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def slim_data(solved_dir, out_dir, seeds):
    """A staging copy of J07's data with only what `tiny_core.make_rows` reads: the answers, their vectors and the
    mean answer, 1 MB instead of 1.6 GB. The full files hold 45,000 teacher vectors per seed that the battery never
    touches. Same tables, checked by tests/test_battery.py."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_data(solved_dir)
    for seed in seeds:
        with np.load(Path(solved_dir) / f"predictions_seed{seed}.npz") as f:
            np.savez(out_dir / f"predictions_seed{seed}.npz", answers=f["answers"], answer_vectors=f["answer_vectors"],
                     mean_answer=f["mean_answer"])
    record = Path(solved_dir) / "measures_seed0.json"
    if record.exists():
        (out_dir / record.name).write_text(record.read_text())
    return out_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--core", choices=["tiny", "scale", "planted", "slim", "compare"],
                        help="tiny: a saved J08 core; scale: a checkpoint of core_scale; planted: a made-up reader for the "
                             "tests; slim: write a staging copy of J07's data; compare: several battery.json files side by side")
    parser.add_argument("--corpus", help="scale: the corpus directory of the seed, with {s}")
    parser.add_argument("--ready-manifest", help="scale: require OR1 readiness of the entire frozen cohort")
    parser.add_argument("--splits", nargs="+", help="world corpus: the splits to score (default: all it has)")
    parser.add_argument("--battery", help="with --against and no --core: the battery.json of the new core")
    parser.add_argument("--against", help="the battery.json of the reference core: print the paired differences and the G9 gate")
    parser.add_argument("--twin", nargs=2, metavar=("NEW", "REFERENCE"), help="the two batteries without a teacher")
    parser.add_argument("--ckpt", help="checkpoint path with {s} for the seed, as in infonce_seed{s}.eqx")
    parser.add_argument("--arm", choices=[*j08.TEACHER_ARMS, j08.CONTROL])
    parser.add_argument("--plant", choices=["end_facts", "perfect"])
    parser.add_argument("--j08", nargs="+", metavar="BATTERY",
                        help="with --against: J08 batteries, printed beside the gate for information; they decide nothing")
    parser.add_argument("--solved", help="J07's data directory (.data/solved); not needed for compare")
    parser.add_argument("--files", nargs="+", help="compare: name=path pairs, the first is the reference")
    parser.add_argument("--seeds", type=int, nargs="+", help="default 0 to 4; 101 to 103 for a world corpus")
    parser.add_argument("--k", type=int, default=4, help="the K that decides")
    parser.add_argument("--out", default="battery.json", help="the JSON to write; for slim, the staging directory")
    parser.add_argument("--quiet", action="store_true")
    a = parser.parse_args(argv)
    if a.ready_manifest is not None and a.core != "scale":
        parser.error("--ready-manifest requires --core scale")
    from experiments import world_battery as WB
    world = a.core == "scale" and a.corpus is not None and WB.is_world(a.corpus, a.seeds)
    a.seeds = a.seeds or (WB.WORLD_SEEDS if world else SEEDS)
    twins = [None, None] if not a.twin else [read_battery(p) for p in a.twin]
    # Verify the same parsed objects the gate will consume, before scoring any seed.
    comparisons = []
    if a.ready_manifest is not None:
        if a.against is not None:
            reference = read_battery(a.against)
            comparisons.append(("reference", "infonce", reference))
        if a.twin:
            comparisons.extend([("new", "classes", twins[0]), ("reference", "classes", twins[1])])

    def against():
        return reference if a.ready_manifest is not None else read_battery(a.against)
    if a.j08 and not a.against:
        parser.error("--j08 needs --against")

    def add_j08(verdict_of_gate, new):
        if a.j08 and new is not None:
            verdict_of_gate["j08 (for information; decides nothing)"] = against_j08(new, {p: read_battery(p) for p in a.j08})

    if a.core is None:
        if not (a.battery and a.against):
            parser.error("give --core, or --battery with --against")
        new = read_battery(a.battery)
        is_world = bool(new and new.get("world"))
        result = (WB.world_gate if is_world else gate)(new, read_battery(a.against), *twins)
        if not is_world:  # J08's cores are printed beside the ladder's gate only; the world gate has no such table
            add_j08(result, new)
        Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
        if not a.quiet:
            (WB.print_world_gate if is_world else print_gate)(result)
        return result
    if a.core == "scale" and not (a.ckpt and a.corpus):
        parser.error("--core scale needs --ckpt and --corpus")
    if a.core == "tiny" and not (a.ckpt and a.arm):
        parser.error("--core tiny needs --ckpt and --arm")
    if a.core == "planted" and not a.plant:
        parser.error("--core planted needs --plant")
    if world:
        result = WB.world_battery(a.ckpt, a.corpus, a.arm, a.seeds, a.k, a.splits, a.ready_manifest, comparisons)
        if a.against:
            result["gate"] = WB.world_gate(result, against(), *twins)
        Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
        if not a.quiet:
            if a.against:
                WB.print_world_gate(result["gate"])
            WB.print_world(result)
        return result
    if a.core != "compare":
        if not a.solved:
            parser.error(f"--core {a.core} needs --solved")
        use_data(a.solved)
    if a.core == "slim":
        print(slim_data(a.solved, a.out, a.seeds))
        return None
    if a.core == "compare":
        if not a.files:
            parser.error("--core compare needs --files name=path ...")
        table = compare(dict(one.split("=", 1) for one in a.files), a.k)
        Path(a.out).write_text(json.dumps(table, indent=1) + "\n")
        if not a.quiet:
            print_compare(table)
        return table
    result = battery(a.core, a.ckpt, a.arm, a.plant, a.seeds, a.k, a.corpus, a.ready_manifest, comparisons)
    if a.against:
        result["gate"] = gate(result, against(), *twins)
        add_j08(result["gate"], result)
    Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
    if not a.quiet:
        if a.against:
            print_gate(result["gate"])
        print_table(result)
    return result


if __name__ == "__main__":
    main()
