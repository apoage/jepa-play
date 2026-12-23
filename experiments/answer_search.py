"""Idea 08, test 2: is it better to search by the predicted answer than by the question?

    embed   --seed 0   teacher vectors of the extra level 3 questions in the archive (GPU, .venv-teacher-gpu)
    measure --seed 0   all searches of one seed -> .data/answer_search/ (CPU)
    look    --seed 0   what the question search finds, and whether the core notices its mistakes; added after the
                       results were known, decides nothing (CPU)
    settle  --seed 0   after an outside check: the classifier with a confidence of its own, and twins apart from size;
                       added after the results were known, decides nothing (CPU)
    combine            five seeds -> notes/results/08-2-answer-search.json, and the tables on the screen (CPU)
    check   --seed 0   the same code with made-up predictions; then `check` without a seed decides on them (CPU)

THE ARCHIVE. An entry is a stored card: its question in ONE sentence form known from training, and its answer. Archives are
kept per level, so every distractor is an answer or question of the same kind. There are only 20 different answers at level 2,
3 at level 3 and 24 in all. So a big archive has many different questions but the same few answers, and searching by predicted
answer is nearly the same as classifying. The archive of the 24 bare answers is reported as its own case.
  level 1: 21 cards, all there are.  level 2: 100, 1,000 and all cards of the seed (about 2,830).
  level 3: 100, 1,000 and 10,000; the ladder has 1,740, the others are made here by the same card code.

THREE SITUATIONS for every question text:
  stored    its own card is in the archive, in another text. The best case for searching by question.
  unstored  its own card is not there, other cards with the same answer are (at 100 entries perhaps none)
  removed   all entries with the right answer are gone. Only "dunno" is right, any named answer is a mistake
Texts that are letter for letter the stored text of their card are left out everywhere.

THE RULES, written before the first real search.

Main arm: the trained arm with the highest tune score at the end of J08 (mean of level 2 "on", "of" and level 3, five seeds).
That is infonce: 99.1, against 96.3 (sigreg) and 94.6 (mse). It is also the best one on J08's test cards, which were known when
this was written; the choice uses tune alone.

Question baselines, the better one counts in each seed: teacher vector of the question -> answer vectors; the same -> stored
question vectors; and, to make it harder, words and word pairs of the question -> those of the stored questions (no teacher).
Whether vectors are centred first is chosen for each baseline and level on tune.

Kill rule. Top-1 (the text of the nearest entry is the right answer; a tie of two texts is wrong) on test_combination, situation
"stored", largest archive. The main arm minus the better question baseline, paired by seed, must have a 95 % t interval over the
five seeds above zero at level 2 AND at level 3. Otherwise the advice is "use plain RAG".

Claim "knows when to say dunno". Fee +1 / 0 / -3, mean of "stored" and "removed", same cells: main arm above zero and above the
better question baseline, both intervals, both levels.

Claim "searching adds something to classifying". Same cells and situation as the kill rule: main arm minus the plain classifier
(J08's control without a teacher, which cannot search; its word is looked up in the archive), interval above zero at both levels.

Confidence. Raw score: similarity to the nearest entry, or its gap to the nearest entry with another text. A staircase from raw
score to stated chance is fitted on the tune cards of the level, half "stored" and half "removed", for each player and archive
size; the raw score with the higher tune fee is used. Answer if the stated chance is above 75 %. Test cards play no part.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import solved_toddler as j07
from experiments import tiny_core as j08
from jepa_play import solved
from jepa_play.archive import NOTHING, Archive, fee, fit_confidence, nearest
from jepa_play.cards import ladder

OUT = ROOT / ".data" / "answer_search"
RESULT = ROOT / "notes" / "results" / "08-2-answer-search.json"
SEEDS = j08.SEEDS
MAIN = "infonce"
PREDICTED = [*j08.TEACHER_ARMS, "J07 step", "J07 toddler"]
QUESTION = ["question -> answers", "question -> questions", "question words -> question words"]
CLASSIFIER = "plain classifier"
SITUATIONS = ["stored", "unstored", "removed"]
SIZES = {1: [21], 2: [100, 1000, None], 3: [100, 1000, 10_000]}  # None: all cards of the seed
LARGEST = {1: "all", 2: "all", 3: "10000"}
BARE = "bare answers"
DATE = "2026-12-23"
BINS = [0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0001]  # of stated confidence, for the reliability table
CHUNK = 512


# --- the stored cards ---


def stored_cards(cards, seed):
    """{level: [(recipe, question text, answer, source)]} in random order. An archive of size n is the first n of them."""
    known = next(c for c in cards if c["split"] == "train" and c["level"] == 3)["wordings"]
    result = {}
    for level in (1, 2, 3):
        rng = np.random.default_rng([seed, level])
        # Level 1 sets three of its known wordings aside for tune: these are not stored.
        usable = len(known) - (j07.TUNE_WORDINGS_1 if level == 1 else 0)
        entries = [(c["recipe"], c["questions"][rng.integers(usable)], c["answer"], f"ladder, seed {seed}, card {i}")
                   for i, c in enumerate(cards) if c["level"] == level and c["split"] != "test_wording"]
        if level == 3:
            entries += extra_cards({e[0] for e in entries}, known, SIZES[3][-1] - len(entries), rng, seed)
        if len({e[0] for e in entries}) != len(entries):
            raise ValueError("a card is stored twice")
        result[level] = [entries[i] for i in rng.permutation(len(entries))]
    return result


def extra_cards(taken, known, count, rng, seed):
    """New level 3 cards: chain lengths as in the ladder, each answer equally often, no card twice."""
    taken, entries = set(taken), []
    while len(entries) < count:
        size = int(rng.choice([3, 4, 5], p=[1260 / 1740, 240 / 1740, 240 / 1740]))
        order = [ladder.OBJECTS[i] for i in rng.permutation(len(ladder.OBJECTS))[:size]]
        kind = ("left", "right", ladder.CANNOT_TELL)[len(entries) % 3]
        directions = (kind,) * (size - 1)
        while kind == ladder.CANNOT_TELL and len(set(directions)) == 1:
            directions = tuple(rng.choice(["left", "right"], size - 1).tolist())
        recipe, _, answer, _ = ladder._chain_card(order, directions)
        if recipe not in taken:
            taken.add(recipe)
            text = ladder._question(3, recipe, known[rng.integers(len(known))], rng)
            entries.append((recipe, text, answer, f"extra, seed {seed}, number {len(entries)}"))
    return entries


def extra_texts(stored):
    return sorted({e[1] for e in stored[3] if e[3].startswith("extra")}, key=lambda text: (len(text), text))


def embed(seed):
    """Fills the teacher's cache; without the teacher's environment it can only read it."""
    from jepa_play.teachers import embed_text

    texts = extra_texts(stored_cards(ladder.make_ladder(seed), seed))
    return dict(zip(texts, embed_text(j07.TEACHER, texts, batch_size=8)[0]))


# --- what is searched with ---


def predicted_vectors(table, seed):
    """{player: [texts, 768]}, minus the average training answer. Rows neither test nor tune stay zero."""
    rows = np.flatnonzero(table["split"] != "train")
    aside = np.flatnonzero(table["tune"] & (table["split"] == "train"))  # level 1: J07 and J08 saved no vectors for these
    aside_texts = [table["texts"][i] for i in aside]
    result = {}
    for arm in j08.TEACHER_ARMS:
        guess = np.zeros((len(table["texts"]), 768), np.float32)
        with np.load(j08.OUT / f"{arm}_seed{seed}.npz") as saved:
            if saved["texts"].tolist() != table["texts"] or (saved["vector_rows"] != rows).any():
                raise ValueError(f"{arm} was run on other cards")
            guess[rows] = saved["vectors"]
            picked = saved[f"trained, K={j08.COMMON['thinking']}"]
        guess[aside] = run_saved_core(arm, seed, table, aside_texts)
        for some in (rows[::97], aside):  # the vectors must give the answers J08 saved
            if (j08.pick(guess[some].astype(float), table["answer_vectors"] - table["mean"], arm) != picked[some]).any():
                raise ValueError(f"{arm} does not give its saved answers again")
        result[arm] = guess
    model, vocabulary = solved.load_model(j07.OUT / f"model_seed{seed}_k{j07.MAIN}.npz")
    with np.load(j07.OUT / f"predictions_seed{seed}.npz") as saved:
        if saved["texts"].tolist() != [table["texts"][i] for i in rows]:
            raise ValueError("J07 has other cards")
        coordinates = {
            "step": solved.encode_teacher(model, np.stack([table["teacher"][text] for text in aside_texts])),
            "toddler": solved.encode_cheap(model, solved.cheap_features(aside_texts, vocabulary)),
        }
        for way in j07.WAYS:
            guess = np.zeros((len(table["texts"]), 768), np.float32)
            guess[rows] = saved[way] - table["mean"]
            guess[aside] = solved.predict(model, coordinates[way]) - table["mean"]
            result[f"J07 {way}"] = guess
    return result


def run_saved_core(arm, seed, table, texts):
    import equinox as eqx
    import jax

    from jepa_play import core

    config = j08.config_of(arm)
    vocabulary = core.make_vocabulary([table["texts"][i] for i in np.flatnonzero(table["train"])])
    params = core.start(config, jax.random.key(0))[0]
    params = eqx.tree_deserialise_leaves(j08.CHECKPOINTS / f"{arm}_seed{seed}.eqx", params)
    numbers = core.encode_words(texts, vocabulary, j08.FULL_LENGTH)
    return core.run_core(core.with_parameters(config, params), numbers, (config.thinking,))[1][config.thinking]


def load(seed):
    """Everything one seed needs: the table of J08, the stored cards, and the vectors of the players."""
    table = j08.make_rows(seed)
    table["teacher"] = j07.teacher_vectors(seed)[0]
    stored = stored_cards(table["cards"], seed)
    table["teacher"].update(embed(seed))
    classes = j08.OUT / f"{j08.CONTROL}_seed{seed}.npz"
    with np.load(classes) as saved:
        if saved["texts"].tolist() != table["texts"]:
            raise ValueError("the control was run on other cards")
        table["class"] = saved[f"trained, K={j08.COMMON['thinking']}"].astype(int)
    table["wording"] = np.array([w for c in table["cards"] for w in c["wordings"]])
    return table, stored, predicted_vectors(table, seed)


# --- searching ---


def masks(own, right, entry_answer, size):
    """Which entries each question may see, [questions, entries], per situation. The order of entries is random and fixed."""
    place, total = np.arange(len(entry_answer))[None, :], len(entry_answer)
    own = own[:, None]
    stored = np.where(own < size, place < size, (place < size - 1) | (place == own))
    unstored = (place != own) & (place < np.where(own < size, min(size + 1, total), size))
    return {"stored": stored, "unstored": unstored, "removed": unstored & (entry_answer[None, :] != right[:, None])}


def run_search(queries, archive, own, right, sizes):
    """{(size name, situation): (named answer or NOTHING, similarity, gap)}. `archive` holds the answers as texts."""
    ids = np.array([int(text) for text in archive.texts])
    parts = {}
    for i in range(0, len(queries), CHUNK):
        rows = slice(i, i + CHUNK)
        similarities = archive.similarities(queries[rows])
        for name, size in sizes.items():
            for situation, allowed in masks(own[rows], right[rows], ids, size).items():
                found = nearest(similarities, archive.text_id, allowed)
                named = np.where(found.row == NOTHING, NOTHING, ids[found.row])
                parts.setdefault((name, situation), []).append((named, found.similarity, found.gap))
    return {key: tuple(np.concatenate(column) for column in zip(*value)) for key, value in parts.items()}


def look_up(named, own, right, ids, sizes):
    """The plain classifier: its word if an entry has it, else nothing. And the share of right entries, for random picks."""
    parts, chance = {}, {}
    for i in range(0, len(named), CHUNK):
        rows = slice(i, i + CHUNK)
        for name, size in sizes.items():
            for situation, allowed in masks(own[rows], right[rows], ids, size).items():
                there = (allowed & (ids[None, :] == named[rows][:, None])).any(1)
                parts.setdefault((name, situation), []).append(np.where(there, named[rows], NOTHING))
                share = (allowed & (ids[None, :] == right[rows][:, None])).sum(1) / np.maximum(allowed.sum(1), 1)
                chance.setdefault((name, situation), []).append(share)
    return {k: np.concatenate(v) for k, v in parts.items()}, {k: np.concatenate(v) for k, v in chance.items()}


def is_right(result, right, situation):
    """Named the right answer, and no other text was equally near."""
    named, _, gap = result
    return (named == right) & (gap > 0) & (situation != "removed")


def judge(results, right, tune):
    """Fit the staircase of one player and size on tune rows, then state a confidence for every row.

    `results` {situation: (named, similarity, gap)}. Returns ({situation: stated chance}, what was fitted).
    """
    hits = {s: is_right(results[s], right, s) for s in results}
    outcome = np.concatenate([hits[s][tune] for s in ("stored", "removed")])
    best = None
    for column, kind in ((1, "similarity"), (2, "gap")):
        scores = np.concatenate([results[s][column][tune] for s in ("stored", "removed")])
        confidence = fit_confidence(scores, outcome)
        points = float(fee(confidence(scores) > 0.75, outcome).mean())
        if best is None or points > best["tune fee"]:
            best = {"kind": kind, "threshold": confidence.threshold(), "tune fee": points, "column": column, "confidence": confidence}
    column, confidence = best.pop("column"), best.pop("confidence")
    stated = {s: np.where(results[s][0] == NOTHING, 0.0, confidence(results[s][column])) for s in results}
    return stated, best


def level_players(level, table, stored, predicted, rows, train_rows):
    """{player: [(note, queries, keys of the entries)]}; if there are several, tune chooses."""
    texts, teacher, answers = [table["texts"][i] for i in rows], table["teacher"], table["answers"]
    entry_answer = np.array([answers.index(e[2]) for e in stored])
    answer_keys = table["answer_vectors"][entry_answer]
    question, keys = np.stack([teacher[t] for t in texts]), np.stack([teacher[e[1]] for e in stored])
    train_texts = [table["texts"][i] for i in train_rows]
    average = np.mean([teacher[t] for t in train_texts], 0)
    vocabulary = solved.make_vocabulary(train_texts)
    words, word_keys, word_train = (
        solved.cheap_features(some, vocabulary).astype(np.float32) for some in (texts, [e[1] for e in stored], train_texts))
    word_average = word_train.mean(0)
    players = {name: [("centred", vectors[rows], answer_keys - table["mean"])] for name, vectors in predicted.items()}
    players[QUESTION[0]] = [("raw", question, answer_keys), ("centred", question - average, answer_keys - table["mean"])]
    players[QUESTION[1]] = [("raw", question, keys), ("centred", question - average, keys - average)]
    players[QUESTION[2]] = [("raw", words, word_keys), ("centred", words - word_average, word_keys - word_average)]
    return players, entry_answer


def summary(named, hit, stated, right_ids, answers, situation):
    """Scores of one player on the rows of one cell."""
    answered = stated > 0.75
    given = Counter(named.tolist())
    return {
        "n": len(named), "top1": float(hit.mean()), "answered": float(answered.mean()),
        "right when answered": float(hit[answered].mean()) if answered.any() else None,
        "fee": float(fee(answered, hit).mean()), "stated": float(stated.mean()),
        "given": {("(nothing)" if a == NOTHING else answers[a]): n / len(named) for a, n in given.most_common(3)},
    }


def reliability(stated, hit):
    """Per bin of stated confidence: [texts, mean stated, share right]."""
    place = np.digitize(stated, BINS) - 1
    return [[int((place == b).sum()), float(stated[place == b].sum()), float(hit[place == b].sum())] for b in range(len(BINS) - 1)]


def cells_of(card, wording):
    """The cells of J07, the whole split, and the single sentence form if it is a new one."""
    level, split = card["level"], card["split"]
    names = {f"{level} | {split}", *j07.cells_of(card)}
    if split == "test_wording" and level > 1:
        kind = f" | {card['recipe'][1][0]}" if level == 2 else ""
        names.add(f"{level} | test_wording{kind} | form {wording}")
    return names


def question_rows(level, table, stored):
    """(tune and test rows, the entry of each one's own card, how many texts were left out as equal to the stored one)."""
    place = {e[0]: i for i, e in enumerate(stored)}
    here = np.flatnonzero((table["level"] == level) & ((table["split"] != "train") | table["tune"]))
    recipes = [table["cards"][c]["recipe"] for c in table["card"][here]]
    same = np.array([stored[place[r]][1] == table["texts"][i] for r, i in zip(recipes, here)])
    return here[~same], np.array([place[r] for r in recipes])[~same], int(same.sum())


def measure_level(level, table, stored, predicted, keep=None):
    """All searches of one level. `keep` limits the players (used by `check`)."""
    answers = table["answers"]
    rows, own, left_out = question_rows(level, table, stored)
    right, tune = table["answer_id"][rows], table["tune"][rows]
    train_rows = np.flatnonzero(table["train"] & (table["level"] == level))
    sizes = {("all" if n in (None, 21) else str(n)): n or len(stored) for n in SIZES[level]}

    players, entry_answer = level_players(level, table, stored, predicted, rows, train_rows)
    if any(answers[a] != e[2] for a, e in zip(entry_answer, stored)):
        raise ValueError("answers of the entries are mixed up")
    labels, sources = [str(a) for a in entry_answer], [e[3] for e in stored]
    results, chosen = {}, {}
    for name, ways in players.items():
        if keep and name not in keep:
            continue
        best = None
        for note, queries, keys in ways:
            archive = Archive(labels, keys, sources, [DATE] * len(labels))
            one = run_search(queries, archive, own, right, sizes)
            score = is_right(one[LARGEST[level], "stored"], right, "stored")[tune].mean()
            if best is None or score > best[0]:
                best = score, note, one
        chosen[name], results[name] = best[1], best[2]

    cells = {}
    for i, row in enumerate(rows):
        if not tune[i]:
            for name in cells_of(table["cards"][table["card"][row]], table["wording"][row]):
                cells.setdefault(name, []).append(i)
    cells = {name: np.array(some) for name, some in sorted(cells.items())}

    # A plain classifier has no vector to search with. Its word is looked up; it states no confidence of its own.
    looked, chance = look_up(table["class"][rows], own, right, entry_answer, sizes)
    numbers = {"entries": {k: int(v) for k, v in sizes.items()}, "centring": chosen, "fitted": {}, "cells": {},
               "texts left out, same as stored": left_out, "answers in the archive": len(set(labels))}
    kept = {"rows": rows}
    for size in sizes:
        for name, one in results.items():
            stated, fitted = judge({s: one[size, s] for s in SITUATIONS}, right, tune)
            numbers["fitted"][f"{size} || {name}"] = fitted
            for situation in SITUATIONS:
                named = one[size, situation][0]
                hit = is_right(one[size, situation], right, situation)
                for cell, some in cells.items():
                    entry = summary(named[some], hit[some], stated[situation][some], right[some], answers, situation)
                    if size == LARGEST[level]:
                        entry["reliability"] = reliability(stated[situation][some], hit[some])
                    numbers["cells"][f"{cell} || {size} || {situation} || {name}"] = entry
                if size == LARGEST[level]:
                    kept[f"{name} | {situation} | named"] = named.astype(np.int8)
                    kept[f"{name} | {situation} | stated"] = stated[situation].astype(np.float32)
        for situation in SITUATIONS:
            named = looked[size, situation]
            hit = (named == right) & (situation != "removed")
            for cell, some in cells.items():
                numbers["cells"][f"{cell} || {size} || {situation} || {CLASSIFIER}"] = summary(
                    named[some], hit[some], (named[some] != NOTHING).astype(float), right[some], answers, situation)
                lucky = float(chance[size, situation][some].mean())
                numbers["cells"][f"{cell} || {size} || {situation} || random entry"] = {
                    "n": len(some), "top1": lucky, "answered": 0.0, "fee": 0.0}  # without confidence it had better be silent
    return numbers, kept


def measure_bare(table, predicted):
    """The 24 answers alone, all levels in one archive. Is searching here the same as classifying?"""
    answers, mean = table["answers"], table["mean"]
    archive = Archive(answers, table["answer_vectors"] - mean, ["ladder"] * len(answers), [DATE] * len(answers))
    test = np.flatnonzero((table["split"] != "train"))
    right, numbers = table["answer_id"][test], {}
    split = np.array([f"{l} | {s}" for l, s in zip(table["level"][test], table["split"][test])])
    for name, vectors in predicted.items():
        found = archive.search(vectors[test])
        gone = archive.search(vectors[test], np.arange(len(answers))[None, :] != right[:, None])
        hit = (found.row == right) & (found.gap > 0)
        numbers[name] = {cell: {
            "top1": float(hit[split == cell].mean()),
            "similarity, right answer there": float(found.similarity[split == cell].mean()),
            "similarity, right answer removed": float(gone.similarity[split == cell].mean()),
        } for cell in np.unique(split)}
        if name in j08.TEACHER_ARMS:
            classified = j08.pick(vectors[test].astype(float), table["answer_vectors"] - mean, name)
            numbers[name]["same answer as classifying"] = float((classified == found.row).mean())
    named = table["class"][test]
    numbers[CLASSIFIER] = {cell: {"top1": float((named == right)[split == cell].mean())} for cell in np.unique(split)}
    return numbers


def measure(seed):
    table, stored, predicted = load(seed)
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"seed": seed, BARE: measure_bare(table, predicted), "levels": {}}
    for level in (1, 2, 3):
        numbers, kept = measure_level(level, table, stored[level], predicted)
        result["levels"][str(level)] = numbers
        np.savez(OUT / f"named_seed{seed}_level{level}.npz", answers=table["answers"], **kept)
        print(f"seed {seed} level {level}: {numbers['entries']}, {len(kept['rows'])} texts, centring {numbers['centring']}", flush=True)
    (OUT / f"measures_seed{seed}.json").write_text(json.dumps(result))


# --- deciding ---


def value(runs, level, cell, size, situation, player, key="top1"):
    """One number per seed."""
    return np.array([run["levels"][str(level)]["cells"][f"{cell} || {size} || {situation} || {player}"][key] for run in runs])


def mixed_fee(runs, level, cell, size, player):
    return np.mean([value(runs, level, cell, size, s, player, "fee") for s in ("stored", "removed")], 0)


def better_question(runs, level, cell, size, situation="stored"):
    return np.max([value(runs, level, cell, size, situation, q) for q in QUESTION], 0)


def decide(runs):
    """The rules at the top of this file."""
    kill, dunno, adds = {}, {}, {}
    for level in (2, 3):
        cell, size = f"{level} | test_combination", LARGEST[level]
        main = value(runs, level, cell, size, "stored", MAIN)
        kill[cell] = j08.interval(main - better_question(runs, level, cell, size))
        points = mixed_fee(runs, level, cell, size, MAIN)
        others = np.max([mixed_fee(runs, level, cell, size, q) for q in QUESTION], 0)
        dunno[cell] = {"fee": j08.interval(points), "minus question": j08.interval(points - others)}
        classifier = f"{cell} || {size} || stored || {CLASSIFIER}"
        if classifier in runs[0]["levels"][str(level)]["cells"]:
            adds[cell] = j08.interval(main - value(runs, level, cell, size, "stored", CLASSIFIER))
    return {
        "main arm": MAIN, "kill rule passed": all(one["low"] > 0 for one in kill.values()), "main minus better question baseline": kill,
        "knows when to say dunno": all(part["low"] > 0 for one in dunno.values() for part in one.values()), "fee": dunno,
        "searching adds to classifying": all(one["low"] > 0 for one in adds.values()), "main minus plain classifier": adds,
    }


def check(seed):
    """Made-up predictions through the same code. "good": the right answer plus noise. "mixed": those of other questions."""
    table, stored, _ = load(seed)
    rng = np.random.default_rng(seed)
    centred = table["answer_vectors"] - table["mean"]
    good = centred[table["answer_id"]] + rng.normal(size=(len(table["texts"]), 768)) * np.sqrt((centred**2).mean()) / 2
    rows = np.flatnonzero((table["split"] != "train") | table["tune"])
    mixed = np.zeros_like(good)
    for level in (1, 2, 3):
        some = rows[table["level"][rows] == level]
        mixed[some] = good[rng.permutation(some)]
    for name, vectors in (("good", good), ("mixed", mixed)):
        result = {"seed": seed, "levels": {str(level): measure_level(level, table, stored[level], {MAIN: vectors.astype(np.float32)})[0]
                                           for level in (2, 3)}}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"check_{name}_seed{seed}.json").write_text(json.dumps(result))
        print(name, seed, "done", flush=True)


# --- looked at afterwards: added when the results were known, decides nothing ---


def right_above_wrong(scores, hit):
    """Chance that a right answer has a higher score than a wrong one (0.5: the score says nothing). None if one kind is missing."""
    if hit.all() or not hit.any():
        return None
    good, bad = np.sort(scores[hit]), scores[~hit]
    below, up_to = np.searchsorted(good, bad, "left"), np.searchsorted(good, bad, "right")
    return float(np.mean(len(good) - up_to + (up_to - below) / 2) / len(good))


def look(seed):
    table, stored, predicted = load(seed)
    measured = json.loads((OUT / f"measures_seed{seed}.json").read_text())["levels"]
    result = {"question search finds": {}, "right above wrong": {}}
    for level in (2, 3):
        cards, entries, size = table["cards"], stored[level], LARGEST[level]
        place = {e[0]: i for i, e in enumerate(entries)}
        for split in ("test_combination", "test_wording"):
            rows = np.flatnonzero((table["level"] == level) & (table["split"] == split))
            recipes = [cards[c]["recipe"] for c in table["card"][rows]]
            keep = np.array([entries[place[r]][1] != table["texts"][i] for r, i in zip(recipes, rows)])
            rows, recipes = rows[keep], [r for r, k in zip(recipes, keep) if k]
            queries, keys = (np.stack([table["teacher"][t] for t in some]) for some in ([table["texts"][i] for i in rows], [e[1] for e in entries]))
            if measured[str(level)]["centring"][QUESTION[1]] == "centred":
                train = np.flatnonzero(table["train"] & (table["level"] == level))
                average = np.mean([table["teacher"][table["texts"][i]] for i in train], 0)
                queries, keys = queries - average, keys - average
            archive = Archive([e[2] for e in entries], keys, [e[3] for e in entries], [DATE] * len(entries))
            found = [entries[r][0] for i in range(0, len(rows), CHUNK) for r in archive.search(queries[i : i + CHUNK]).row]
            objects = lambda recipe: {name for a, _, b in recipe[0] for name in (a, b)}
            share = {
                "its own card": np.mean([f == r for f, r in zip(found, recipes)]),
                "another question about the same facts": np.mean([f != r and f[0] == r[0] for f, r in zip(found, recipes)]),
                "the same objects, other facts": np.mean([f[0] != r[0] and objects(f) == objects(r) for f, r in zip(found, recipes)]),
                "other objects": np.mean([objects(f) != objects(r) for f, r in zip(found, recipes)]),
            }
            result["question search finds"][f"{level} | {split} || {size}"] = {k: float(v) for k, v in share.items()}
            # The core, with one entry per answer: duplicates change neither the similarity nor the gap.
            ids = np.array(sorted({table["answers"].index(e[2]) for e in entries}))
            found = Archive([str(a) for a in ids], table["answer_vectors"][ids] - table["mean"], [""] * len(ids), [DATE] * len(ids)).search(
                predicted[MAIN][rows])
            hit = ids[found.row] == table["answer_id"][rows]
            result["right above wrong"][f"{level} | {split}"] = {
                "similarity": right_above_wrong(found.similarity, hit), "gap": right_above_wrong(found.gap, hit), "wrong texts": int((~hit).sum())}
    (OUT / f"look_seed{seed}.json").write_text(json.dumps(result))
    print(json.dumps(result, indent=1))


# Added after an outside check of the page. How to read it, written before its first run; the kill rule is untouched.
#   Classifier with confidence: J08 saved its 24 outputs. Raw score: log odds of its word (rises with the softmax), or the gap
#   to the second output. Same staircase, tune cards, fee and choice as for the others. If its word is not in the archive it says
#   dunno. Shown twice: free to name all 24 answers, and only those of the level, as search is. "The vector's confidence is
#   better" may be said only if infonce minus this classifier (mean fee of stored and removed) has an interval above zero.
#   Twins: other facts about the same objects. For one size, all twins of the question's card are stored, or none; the rest is
#   filled up in the fixed order, own card always there. "Twins hurt": none minus all is above zero at the same size.
#   "Size alone hurts": smallest minus largest, both without twins, is above zero.


def with_outputs(outputs, right, own, ids, allowed_answers=None):
    """The classifier as a player for `judge`: {situation: (named, log odds, gap)} with the whole archive."""
    outputs = np.array(outputs, float)
    if allowed_answers is not None:
        outputs[:, np.setdiff1d(np.arange(outputs.shape[1]), allowed_answers)] = -np.inf
    word, every = outputs.argmax(1), np.arange(len(outputs))
    top = outputs[every, word]
    outputs[every, word] = -np.inf
    odds, gap = top - np.logaddexp.reduce(outputs, 1), top - outputs.max(1)
    looked, _ = look_up(word, own, right, ids, {"all": len(ids)})
    results = {}
    for situation in SITUATIONS:
        named = looked["all", situation]
        results[situation] = named, np.where(named == NOTHING, -np.inf, odds), np.where(named == NOTHING, 0.0, gap)
    return results


def twin_groups(entries):
    """(number of the set of objects, number of the facts) per entry. Twins: same first number, other second one."""
    objects = [tuple(sorted({name for a, _, b in e[0][0] for name in (a, b)})) for e in entries]
    first, second = {}, {}
    return (np.array([first.setdefault(o, len(first)) for o in objects]),
            np.array([second.setdefault(e[0][0], len(second)) for e in entries]))


def twin_mask(own, group, facts, size, keep_twins):
    """[questions, entries]: the own card, all or none of its twins, then others in the fixed order up to `size`."""
    twins = (group[None, :] == group[own][:, None]) & (facts[None, :] != facts[own][:, None])
    fixed = np.arange(len(group))[None, :] == own[:, None]
    if keep_twins:
        fixed = fixed | twins
    others = ~fixed & ~twins
    return fixed | (others & (np.cumsum(others, 1) <= size - fixed.sum(1, keepdims=True))), twins


def settle(seed):
    table, stored, predicted = load(seed)
    measured = json.loads((OUT / f"measures_seed{seed}.json").read_text())["levels"]
    result = {"classifier with confidence": {}, "fitted": {}, "twins": {}}
    # Its outputs for tune and test; the level 1 texts set aside for tune were not saved.
    with np.load(j08.OUT / f"{j08.CONTROL}_seed{seed}.npz") as saved:
        outputs = np.full((len(table["texts"]), len(table["answers"])), np.nan)
        outputs[saved["vector_rows"]] = saved["vectors"]
    aside = np.flatnonzero(table["tune"] & (table["split"] == "train"))
    outputs[aside] = run_saved_core(j08.CONTROL, seed, table, [table["texts"][i] for i in aside])
    known = np.isfinite(outputs).all(1)
    agree = float((outputs[known].argmax(1) == table["class"][known]).mean())
    result["largest output is the saved answer"] = agree
    if agree < 0.999:
        raise ValueError("these are not the outputs behind the saved answers")

    for level in (1, 2, 3):
        entries = stored[level]
        rows, own, _ = question_rows(level, table, entries)
        right, tune, split = table["answer_id"][rows], table["tune"][rows], table["split"][rows]
        ids = np.array([table["answers"].index(e[2]) for e in entries])
        for note, limit in (("all 24 answers", None), ("answers of the level", np.unique(ids))):
            one = with_outputs(outputs[rows], right, own, ids, limit)
            stated, fitted = judge(one, right, tune)
            fitted["kind"] = {"similarity": "log odds"}.get(fitted["kind"], fitted["kind"])
            result["fitted"][f"{level} | {note}"] = fitted
            for name in np.unique(split[~tune]):
                some = (split == name) & ~tune
                for situation in SITUATIONS:
                    hit = is_right(one[situation], right, situation)
                    result["classifier with confidence"][f"{level} | {name} || {situation} || {note}"] = summary(
                        one[situation][0][some], hit[some], stated[situation][some], right[some], table["answers"], situation)
        if level > 1:
            result["twins"].update(twins_or_size(level, table, entries, predicted[MAIN], rows, own, measured[str(level)]["centring"][QUESTION[1]]))
    (OUT / f"settle_seed{seed}.json").write_text(json.dumps(result))
    print(f"seed {seed} settled", flush=True)


def twins_or_size(level, table, entries, guess, rows, own, centring):
    """Question search and infonce with a chosen archive: as measured, or by size with all or no twins."""
    split, right = table["split"][rows], table["answer_id"][rows]
    group, facts = twin_groups(entries)
    ids = np.array([table["answers"].index(e[2]) for e in entries])
    queries, keys = (np.stack([table["teacher"][t] for t in some]) for some in ([table["texts"][i] for i in rows], [e[1] for e in entries]))
    if centring == "centred":
        train = np.flatnonzero(table["train"] & (table["level"] == level))
        average = np.mean([table["teacher"][table["texts"][i]] for i in train], 0)
        queries, keys = queries - average, keys - average
    labels, blank = [str(i) for i in ids], [""] * len(ids)
    archives = {QUESTION[1]: (queries, Archive(labels, keys, blank, blank)),
                MAIN: (guess[rows], Archive(labels, table["answer_vectors"][ids] - table["mean"], blank, blank))}
    ladder_only = np.array([e[3].startswith("ladder") for e in entries])
    sizes, result = {("all" if n is None else str(n)): n or len(entries) for n in SIZES[level]}, {}
    if level == 3:
        sizes["1740"] = int(ladder_only.sum())
    for name in np.unique(split[~table["tune"][rows]]):
        some, parts = np.flatnonzero(split == name), {}
        for i in range(0, len(some), CHUNK):
            part = some[i : i + CHUNK]
            similar = {player: archive.similarities(q[part]) for player, (q, archive) in archives.items()}
            for size_name, size in sizes.items():
                shown = {"as drawn": masks(own[part], right[part], ids, size)["stored"]}
                for keep, note in ((True, "all twins"), (False, "no twins")):
                    shown[note], twins = twin_mask(own[part], group, facts, size, keep)
                # Added after the first run of `settle`, to compare with the outside check: hides the same facts with another question too.
                shown["no other card of these objects"] = shown["no twins"] & ((group[None, :] != group[own[part]][:, None]) | (np.arange(len(group))[None, :] == own[part][:, None]))
                if size_name == "1740":
                    shown["the ladder's own"] = np.broadcast_to(ladder_only, twins.shape)
                for note, allowed in shown.items():
                    if not allowed[np.arange(len(part)), own[part]].all():
                        raise ValueError("the own card is missing")
                    numbers = [allowed.sum(1), (allowed & twins).sum(1)]
                    for player, (_, archive) in archives.items():
                        found = nearest(similar[player], archive.text_id, allowed)
                        numbers.append((ids[found.row] == right[part]) & (found.gap > 0))
                    parts.setdefault(f"{level} | {name} || {size_name} || {note}", []).append(numbers)
        for key, some_numbers in parts.items():
            entries_seen, twins_seen, *hits = np.concatenate([np.array(n, float) for n in some_numbers], 1).mean(1)
            result[key] = {"n": len(some), "entries": float(entries_seen), "twins": float(twins_seen), **dict(zip(archives, map(float, hits)))}
    return result


def settled(runs, extra):
    """Five seeds of `settle`, compared pair by pair."""
    result = {"infonce minus classifier with confidence, mean fee": {}, "classifier with confidence, mean fee": {},
              "infonce minus classifier, top1": {}, "twins": {}}
    for note in ("all 24 answers", "answers of the level"):
        for key in extra[0]["classifier with confidence"]:
            cell, situation, which = key.split(" || ")
            if situation != "stored" or which != note:
                continue
            level = int(cell[0])
            get = lambda s, what: np.array([e["classifier with confidence"][f"{cell} || {s} || {note}"][what] for e in extra])
            points = np.mean([get(s, "fee") for s in ("stored", "removed")], 0)
            result["classifier with confidence, mean fee"][f"{cell} || {note}"] = j08.interval(points)
            result["infonce minus classifier with confidence, mean fee"][f"{cell} || {note}"] = j08.interval(
                mixed_fee(runs, level, cell, LARGEST[level], MAIN) - points)
            result["infonce minus classifier, top1"][f"{cell} || {note}"] = j08.interval(
                value(runs, level, cell, LARGEST[level], "stored", MAIN) - get("stored", "top1"))
    cells = sorted({key.split(" || ")[0] for key in extra[0]["twins"]})
    for cell in cells:
        get = lambda size, note, who=QUESTION[1]: np.array([e["twins"][f"{cell} || {size} || {note}"][who] for e in extra])
        sizes = ["100", "1000", LARGEST[int(cell[0])]]
        one = result["twins"][cell] = {f"no twins minus all twins, {size}": j08.interval(get(size, "no twins") - get(size, "all twins")) for size in sizes}
        for note in ("no twins", "all twins"):
            one[f"smallest minus largest, {note}"] = j08.interval(get(sizes[0], note) - get(sizes[-1], note))
            for size in sizes:
                one[f"infonce minus question search, {note}, {size}"] = j08.interval(get(size, note, MAIN) - get(size, note))
    return result


def print_settled(found, extra):
    print("\nSETTLED AFTERWARDS, decides nothing (points x 100)")
    for name, one in found.items():
        for key, some in one.items():
            for what, gap in ([("", some)] if "mean" in some else some.items()):
                print(f"  {name} | {key} {what}: {100 * gap['mean']:.1f} ({100 * gap['low']:.1f} to {100 * gap['high']:.1f}), seeds {np.round(gap['seeds'], 3).tolist()}")
    for part in ("classifier with confidence", "twins"):
        for key in extra[0][part]:
            numbers = {k: np.mean([e[part][key][k] or 0 for e in extra]) for k, v in extra[0][part][key].items() if k != "given"}
            print(f"  {key}: " + ", ".join(f"{k} {v:.3f}" for k, v in numbers.items()))
    print("  fitted", [e["fitted"] for e in extra], "saved answers again", [e["largest output is the saved answer"] for e in extra])


def slim(one):
    """Five digits are enough for the notes."""
    if isinstance(one, float):
        return round(one, 5) if np.isfinite(one) else None
    if isinstance(one, dict):
        return {key: slim(value) for key, value in one.items()}
    return [slim(value) for value in one] if isinstance(one, list) else one


def combine():
    runs = [json.loads((OUT / f"measures_seed{seed}.json").read_text()) for seed in SEEDS]
    result = {"rules": __doc__, "decision": decide(runs), "seeds": runs}
    print_tables(result)
    # The file for git: single sentence forms only for the largest archive. A threshold of null means "never answer".
    for run in runs:
        for level, one in run["levels"].items():
            one["cells"] = {k: v for k, v in one["cells"].items() if "| form" not in k or f"|| {LARGEST[int(level)]} ||" in k}
    extra = [json.loads((OUT / f"settle_seed{seed}.json").read_text()) for seed in SEEDS]
    result["settled afterwards, decides nothing"] = {"five seeds": settled(runs, extra), "seeds": extra}
    print_settled(result["settled afterwards, decides nothing"]["five seeds"], extra)
    result["looked at afterwards, decides nothing"] = [json.loads((OUT / f"look_seed{seed}.json").read_text()) for seed in SEEDS]
    RESULT.write_text(json.dumps(slim(result), separators=(",", ":"), allow_nan=False) + "\n")


def print_tables(result):
    runs = result["seeds"]

    def show(values):
        return f"{100 * np.mean(values):.1f} ± {100 * np.std(values, ddof=1):.1f}"

    def gap(one):
        return f"{100 * one['mean']:.1f} ({100 * one['low']:.1f} to {100 * one['high']:.1f})"

    d = result["decision"]
    print("KILL RULE passed:", d["kill rule passed"], {c: gap(v) for c, v in d["main minus better question baseline"].items()})
    print("dunno:", d["knows when to say dunno"], {c: {k: gap(v) for k, v in one.items()} for c, one in d["fee"].items()}, "(points x 100)")
    print("adds to classifying:", d["searching adds to classifying"], {c: gap(v) for c, v in d["main minus plain classifier"].items()})
    print("\nBARE ANSWERS, 24 entries")
    for player in runs[0][BARE]:
        for cell in runs[0][BARE][player]:
            some = [run[BARE][player][cell] for run in runs]
            print(f"  {player} | {cell}: " + (show(some) if isinstance(some[0], float) else ", ".join(
                f"{k} {show([s[k] for s in some])}" for k in some[0])))
    for level in runs[0]["levels"]:
        one = runs[0]["levels"][level]
        print(f"\nLEVEL {level}: entries {[r['levels'][level]['entries'] for r in runs]}, left out {[r['levels'][level]['texts left out, same as stored'] for r in runs]}")
        for r in runs:
            print("  centring", r["levels"][level]["centring"])
        for name in one["fitted"]:
            some = [r["levels"][level]["fitted"][name] for r in runs]
            print("  fitted", name, [(s["kind"], round(s["threshold"], 3), round(s["tune fee"], 3)) for s in some])
        names = sorted({tuple(key.split(" || ")[:3]) for key in one["cells"] if "form" not in key})
        for cell, size, situation in names:
            print(f"\n{cell} || {size} || {situation}   texts {value(runs, level, cell, size, situation, MAIN, 'n').astype(int).tolist()}")
            for player in [*PREDICTED, *QUESTION, CLASSIFIER, "random entry"]:
                get = lambda key: value(runs, level, cell, size, situation, player, key)
                line = f"  {player}: top1 {show(get('top1'))} | answered {show(get('answered'))} | fee {get('fee').mean():+.3f} ± {get('fee').std(ddof=1):.3f}"
                if player != "random entry":
                    given = Counter()
                    for r in runs:
                        given.update({a: s / len(runs) for a, s in r["levels"][level]["cells"][f"{cell} || {size} || {situation} || {player}"]["given"].items()})
                    line += f" | stated {show(get('stated'))} | " + ", ".join(f"{a} {100 * s:.0f}" for a, s in given.most_common(3))
                print(line)
    print("\nRELIABILITY, largest archive, half stored, half removed: texts, stated, right")
    for player in [*PREDICTED, *QUESTION]:
        for level, cell in ((1, "1 | test_wording"), (2, "2 | test_combination"), (2, "2 | test_wording"), (3, "3 | test_combination"),
                            (3, "3 | test_wording"), (3, "3 | test_longer")):
            total = sum(np.array(r["levels"][str(level)]["cells"][f"{cell} || {LARGEST[level]} || {s} || {player}"]["reliability"])
                        for r in runs for s in ("stored", "removed"))
            print(f"  {player} | {cell}: " + "; ".join(
                f"{BINS[b]}-{min(BINS[b + 1], 1)}: {int(n)} {100 * s / n:.1f} {100 * g / n:.1f}" for b, (n, s, g) in enumerate(total) if n))
    print("\nNEW SENTENCE FORMS one by one, largest archive, stored: right / answered / stated, per seed")
    for player in [*PREDICTED, *QUESTION, CLASSIFIER]:
        for r in runs:
            for level in ("2", "3"):
                for key, one in r["levels"][level]["cells"].items():
                    cell, size, situation, who = key.split(" || ")
                    if "form" in cell and who == player and size == LARGEST[int(level)] and situation == "stored":
                        print(f"  {player} | seed {r['seed']} | {cell}: {100 * one['top1']:.0f} / {100 * one['answered']:.0f} / {100 * one['stated']:.0f}, fee {one['fee']:+.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", choices=["embed", "measure", "look", "settle", "combine", "check"])
    parser.add_argument("--seed", type=int)
    a = parser.parse_args()
    if a.job in ("embed", "measure", "look", "settle") and a.seed is None:
        parser.error("embed, measure, look and settle need --seed")
    if a.job == "check" and a.seed is None:
        for name in ("good", "mixed"):
            made_up = [json.loads((OUT / f"check_{name}_seed{seed}.json").read_text()) for seed in SEEDS]
            print(name, json.dumps(decide(made_up), indent=1))
    elif a.job == "embed":
        vectors = embed(a.seed)
        print(f"seed {a.seed}: {len(vectors)} extra texts, {len(np.unique(np.stack(list(vectors.values())), axis=0))} different vectors")
    elif a.job == "combine":
        combine()
    else:
        {"measure": measure, "look": look, "settle": settle, "check": check}[a.job](a.seed)
