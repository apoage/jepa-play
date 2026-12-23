"""Idea 08, test 1: how far up the ladder does a toddler get that was solved, not trained?

    embed   --seed 0   teacher vectors of the texts that earlier seeds do not have (GPU, .venv-teacher-gpu)
    measure --seed 0   fit, score, save the model and its predictions in .data/solved/ (CPU, .venv)
    again   --seed 0   follow-up, written after the results were known; decides nothing (CPU)
    look    --seed 0   what the saved answers have in common, added after a review; decides nothing (CPU)
    combine            five seeds -> notes/results/08-1-solved-toddler.json, and the tables on the screen
    check              two fake teachers through the same measuring and deciding code

THE RULES, written before any real vector was measured. Only k = 64 decides; 16, 256 and 768 are shown beside it.

Kill rule. On level 1, test_wording, both ways through the model (`step` and `toddler`) must beat the average vector in at
least 4 of 5 seeds, on top-1 AND on the cosine to the right answer, and beat all 20 of their shuffled twins on top-1.
"Average vector" is the mean answer of level 1 alone, which is a harder bar than the mean over all levels.
`step` is part of the rule because a nonsense teacher can still give every card its own vector, which `toddler` could learn.

Claims about relations or deduction. Only on the cells of `BARS`, all from test_combination or test_longer. A way is "above
the lazy players" if the 95 % t interval of (its top-1 - the strongest lazy player) over the five seeds lies above zero, and
it beats all 20 shuffled twins in at least 4 of 5 seeds.
  level 2, "what is on the left?"     word counter, coin flip between the two named objects, commonest answer
  level 2, "what is left of the ball?"  no claim possible: naming the other object is always right
  level 3, new triples                word counter, one_fact. (end_facts solves a triple completely, so it is no shortcut there)
  level 3, longer chains              word counter, one_fact, end_facts
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jepa_play import solved
from jepa_play.cards.ladder import CANNOT_TELL, ON, OPPOSITE, WORDINGS_2, _partial_readers, lazy_scores, make_ladder

OUT = ROOT / ".data" / "solved"
RESULT = ROOT / "notes" / "results" / "08-1-solved-toddler.json"
TEACHER = "embeddinggemma-2"

SEEDS = [0, 1, 2, 3, 4]
SIZES = [16, 64, 256, 768]  # 768 keeps everything: it shows what the shrinking costs
MAIN = 64
SHUFFLES = 20
SEEDS_NEEDED = 4
T_95 = 2.776  # Student's t, 4 degrees of freedom
TUNE_WORDINGS_1 = 3  # level 1 has no tune cards, so its last 3 training wordings choose penalties and are not fitted
WAYS = ["step", "toddler"]

# cell: lazy players that make the bar. "coin" is a flip between the two objects in the scene.
BARS = {
    "2 | test_combination, new pair | on": ["word_bag", "word_bag_kind", "commonest", "coin"],
    "2 | test_combination, new object_side | on": ["word_bag", "word_bag_kind", "commonest", "coin"],
    "3 | test_combination, new triple": ["word_bag", "commonest", "one_fact"],
    "3 | test_longer": ["word_bag", "commonest", "one_fact", "end_facts"],
}


# --- texts and vectors ---


def texts_of(seed):
    cards = make_ladder(seed)
    return {text for card in cards for text in [*card["questions"], card["answer"]]}


def new_texts(seed):
    """Texts no earlier seed has, shortest first, so that a batch needs little padding."""
    earlier = set().union(*(texts_of(s) for s in range(seed)))
    return sorted(texts_of(seed) - earlier, key=lambda text: (len(text), text))


def embed(seed):
    from jepa_play.teachers import embed_text

    texts = new_texts(seed)
    vectors, _ = embed_text(TEACHER, texts, batch_size=8)
    lengths = np.linalg.norm(vectors, axis=1)
    print(f"seed {seed}: {len(texts)} new texts, {len(np.unique(vectors, axis=0))} different vectors, "
          f"length {lengths.min():.6f} to {lengths.max():.6f}")


def teacher_vectors(seed):
    """{text: vector} from the teacher's cache. Outside the teacher environment a missing file stops the run."""
    from jepa_play.teachers import embed_text

    wanted, found = texts_of(seed), {}
    for s in range(seed + 1):
        texts = new_texts(s)
        vectors, record = embed_text(TEACHER, texts)
        found.update((text, vector) for text, vector in zip(texts, vectors) if text in wanted)
    return found, record


# --- cells: which texts are scored together ---


def cells_of(card):
    """Names of the groups a card belongs to. The first is its split."""
    level, split, ask = card["level"], card["split"], card["recipe"][1][0]
    if split == "test_combination":
        split += f", new {card['held_out']}"
    if level == 1:
        return [f"1 | {split}"]
    if level == 2:
        return [f"2 | {split} | {ask}"]
    names = [f"3 | {split}"]
    if split == "test_longer":
        names.append(f"3 | {split} | length {len(card['recipe'][0]) + 1}")
    if card["answer"] != CANNOT_TELL:
        names.append(f"3 | {split} | answer left or right")
    else:
        names.append(f"3 | {split} | answer cannot tell")
        if split == "test_longer" and _partial_readers(card)[1] != CANNOT_TELL:
            names.append(f"3 | {split} | answer cannot tell, end facts agree")
    return names


def lazy_of(cell, cards):
    """Lazy players for one cell. Fitted on all train cards of the level."""
    level = int(cell[0])
    train = [card for card in cards if card["level"] == level and card["split"] == "train"]
    here = [card for card in cards if cell in cells_of(card)]
    split = here[0]["split"]
    if split == "train":
        train = here = [card for card in train if cell in cells_of(card)]
        return lazy_scores(here)[level, split]
    result = lazy_scores(train + here)[level, split]
    if level == 2:
        kind = here[0]["recipe"][1][0]
        same_kind = [card for card in train if card["recipe"][1][0] == kind]
        result["word_bag_kind"] = lazy_scores(same_kind + here)[level, split]["word_bag"]
        result["coin"] = 0.5 if kind == "on" else 1.0  # "of": the other object is always right
    return result


# --- one seed ---


def make_table(cards, vectors):
    """One row per question text."""
    rows = [(i, w, text) for i, card in enumerate(cards) for w, text in enumerate(card["questions"])]
    card, wording, texts = np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), [r[2] for r in rows]
    level = np.array([c["level"] for c in cards])[card]
    split = np.array([c["split"] for c in cards])[card]
    answers = sorted({c["answer"] for c in cards})
    answer_id = np.array([answers.index(c["answer"]) for c in cards])[card]
    known = len(next(c for c in cards if c["split"] == "train")["wordings"])
    set_aside = (level == 1) & (split == "train") & (wording >= known - TUNE_WORDINGS_1)
    return {
        "texts": texts, "card": card, "level": level, "split": split, "answer_id": answer_id, "answers": answers,
        "answer_vectors": np.stack([vectors[a] for a in answers]).astype(float),
        "teacher": np.stack([vectors[t] for t in texts]).astype(np.float32),
        "train": (split == "train") & ~set_aside, "tune": (split == "tune") | set_aside,
    }


def shuffle_answers(table, rng):
    """New answer ids per card, permuted within each level, for train and tune cards apart."""
    first = np.unique(table["card"], return_index=True)[1]  # row of each card; cards are numbered 0, 1, ...
    of_card = table["answer_id"][first].copy()
    for level in np.unique(table["level"]):
        for split in ("train", "tune"):
            here = np.flatnonzero((table["level"][first] == level) & (table["split"][first] == split))
            of_card[here] = rng.permutation(of_card[here])
    return of_card[table["card"]]


def nearest_card(train_vectors, train_cards, answers, vectors):
    """Answer id of the nearest training card by cosine. -1 if equally near cards disagree."""
    train_answer = np.array([answers[card] for card in train_cards])

    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    train_unit, result = unit(train_vectors), []
    for start in range(0, len(vectors), 4096):
        scores = unit(vectors[start : start + 4096].astype(np.float64)) @ train_unit.T
        for row in scores >= scores.max(1, keepdims=True) - solved.TIE:
            near = np.unique(train_answer[row])
            result.append(near[0] if len(near) == 1 else -1)
    return np.array(result)


def cosine_to(guess, right):
    return (guess * right).sum(1) / np.linalg.norm(guess, axis=1) / np.linalg.norm(right, axis=1)


def measure(cards, vectors, seed, shuffles=SHUFFLES):
    """Returns (numbers, models, vocabulary, table, predictions of the main size)."""
    table = make_table(cards, vectors)
    texts, right, truth = table["texts"], table["answer_id"], table["answer_vectors"]
    train, tune, card = table["train"], table["tune"], table["card"]
    vocabulary = solved.make_vocabulary([texts[i] for i in np.flatnonzero(train)])
    features = solved.cheap_features(texts, vocabulary)
    # All answers lie in a space of at most 24 dimensions. Turning them into it changes no distance and saves time.
    basis = np.linalg.qr(truth.T)[0]
    small_truth = truth @ basis

    def part(rows):
        return {"features": features[rows], "teacher": table["teacher"][rows].astype(float), "card": card[rows],
                "level": table["level"][rows], "answer": small_truth[right[rows]]}

    train_rows, tune_rows = part(train), part(tune)
    models = solved.fit(train_rows, tune_rows, SIZES)

    names = [cells_of(c) for c in cards]
    cells = {}
    for row, one in enumerate(card):
        for name in names[one]:
            cells.setdefault(name, []).append(row)
    cells = {name: np.array(rows) for name, rows in sorted(cells.items())}

    def by_cell(picked):
        return {name: float((picked[rows] == right[rows]).mean()) for name, rows in cells.items()}

    def in_detail(picked):
        """Top-1, and what is answered: a score near chance can hide a constant answer."""
        result = {}
        for name, rows in cells.items():
            given = Counter(picked[rows].tolist())
            result[name] = {
                "top1": float((picked[rows] == right[rows]).mean()),
                "given": {(table["answers"][a] if a >= 0 else "(tie)"): n / len(rows) for a, n in given.most_common(4)},
            }
            if name.startswith("2"):
                named = [table["answers"][p] in {f for f in (cards[c]["recipe"][0][0][0], cards[c]["recipe"][0][0][2])}
                         if p >= 0 else False for p, c in zip(picked[rows], card[rows])]
                result[name]["names_one_of_the_two"] = float(np.mean(named))
        return result

    first = np.unique(card[train], return_index=True)[1]
    card_weights = solved.equal_levels(train_rows["level"][first])
    tune_weights = solved.equal_levels(tune_rows["level"])
    mean_answer = card_weights @ train_rows["answer"][first]

    # Card averages for the row "step, averaged": the teacher's mean over all wordings of the test card.
    _, averages = solved.average_cards(table["teacher"].astype(float), card)
    ways, predictions, coordinates = {}, {}, {}
    for k, model in models.items():
        inputs = {
            "step": solved.encode_teacher(model, table["teacher"]),
            "toddler": solved.encode_cheap(model, features),
            "step, averaged": solved.encode_teacher(model, averages)[card],
        }
        for way, x in inputs.items():
            guess = solved.predict(model, x)
            entry = {"cells": in_detail(solved.choose(guess, small_truth, mean_answer))}
            cosine = cosine_to(guess, small_truth[right])
            for name, rows in cells.items():
                entry["cells"][name]["cosine"] = float(cosine[rows].mean())
            ways[f"{way}, k={k}"] = entry
            if way in WAYS:
                coordinates[way, k] = x
                if k == MAIN:
                    predictions[way] = guess
    train_question = solved.average_cards(train_rows["teacher"], train_rows["card"])[1]
    train_coordinates = {k: solved.encode_teacher(m, train_question) for k, m in models.items()}
    tune_coordinates = {k: solved.encode_teacher(m, tune_rows["teacher"]) for k, m in models.items()}

    # Shuffled twins: the same fit with the answers of the cards mixed up. The encoder never sees an answer.
    twins = {f"{way}, k={k}": {name: [] for name in cells} for way in WAYS for k in SIZES}
    for run in range(shuffles):
        mixed = small_truth[shuffle_answers(table, np.random.default_rng([seed, run]))]
        mixed_answer = mixed[train][first]
        for k in SIZES:
            predictor, _ = solved.fit_predictor(
                train_coordinates[k], mixed_answer, card_weights, tune_coordinates[k], mixed[tune], tune_weights)
            for way in WAYS:
                picked = solved.choose(solved.apply(predictor, coordinates[way, k]), small_truth, mean_answer)
                for name, score in by_cell(picked).items():
                    twins[f"{way}, k={k}"][name].append(score)

    # Baselines.
    others = {}
    level_mean, commonest = np.zeros((len(card), small_truth.shape[1])), np.zeros(len(card), int)
    for level in np.unique(table["level"]):
        of_level = train_rows["level"][first] == level
        here = table["level"] == level
        level_mean[here] = train_rows["answer"][first][of_level].mean(0)
        commonest[here] = np.bincount(right[train][first][of_level]).argmax()
    others["average vector"] = {"cells": in_detail(solved.choose(level_mean, small_truth, mean_answer))}
    cosine = cosine_to(level_mean, small_truth[right])
    for name, rows in cells.items():
        others["average vector"]["cells"][name]["cosine"] = float(cosine[rows].mean())
    others["commonest answer"] = {"cells": in_detail(commonest)}

    card_answers = {c: right[np.flatnonzero(card == c)[0]] for c in np.unique(card[train])}
    centre = models[MAIN]["mean"]
    others["nearest training question, teacher"] = {"cells": in_detail(
        nearest_card(train_question - centre, np.unique(card[train]), card_answers, table["teacher"] - centre))}
    train_features = solved.average_cards(features[train].astype(float), card[train])[1]
    centre = card_weights @ train_features
    others["nearest training question, cheap features"] = {"cells": in_detail(
        nearest_card(train_features - centre, np.unique(card[train]), card_answers, features - centre))}

    # No teacher at all: cheap features straight to the answer vector. Shows what the features alone allow.
    products = solved.moments(features[train], train_rows["answer"], solved.equal_levels(train_rows["level"]))
    tried = [solved.ridge(products, penalty) for penalty in solved.PENALTIES]
    errors = [solved._errors(solved.apply(t, features[tune]), tune_rows["answer"], tune_weights).sum() for t in tried]
    straight = solved.apply(tried[int(np.argmin(errors))], features)
    others["cheap features straight to the answer"] = {"cells": in_detail(solved.choose(straight, small_truth, mean_answer))}

    # Turn the answers back into the teacher's space for saving.
    for model in models.values():
        model["predictor"] = {**model["predictor"], "slope": model["predictor"]["slope"] @ basis.T,
                              "mean_y": model["predictor"]["mean_y"] @ basis.T}
    numbers = {
        "seed": seed, "texts": {name: len(rows) for name, rows in cells.items()},
        "cards": {name: int(len(np.unique(card[rows]))) for name, rows in cells.items()},
        "lazy": {name: lazy_of(name, cards) for name in cells},
        "ways": ways, "shuffled": twins, "others": others,
        "models": {str(k): {key: float(m[key]) for key in ("encoder_penalty", "predictor_penalty", "kept_variance")}
                   for k, m in models.items()},
        "straight_penalty": float(solved.PENALTIES[int(np.argmin(errors))]), "features": len(vocabulary),
    }
    return numbers, models, vocabulary, table, {way: guess @ basis.T for way, guess in predictions.items()}


def measure_seed(seed):
    vectors, record = teacher_vectors(seed)
    numbers, models, vocabulary, table, predictions = measure(make_ladder(seed), vectors, seed)
    numbers["teacher"] = record
    OUT.mkdir(parents=True, exist_ok=True)
    for k in (16, 64, 256):
        solved.save_model(OUT / f"model_seed{seed}_k{k}.npz", models[k], vocabulary)
    rows = table["split"] != "train"
    np.savez(
        OUT / f"predictions_seed{seed}.npz", texts=np.array(table["texts"])[rows], card=table["card"][rows],
        level=table["level"][rows], split=table["split"][rows], answer_id=table["answer_id"][rows],
        answers=table["answers"], answer_vectors=table["answer_vectors"], mean_answer=models[MAIN]["predictor"]["mean_y"],
        **{way: guess[rows].astype(np.float32) for way, guess in predictions.items()},
    )
    (OUT / f"measures_seed{seed}.json").write_text(json.dumps(numbers, indent=1))
    print(f"seed {seed} done, {numbers['features']} features, {numbers['models']}")


# --- follow-up, written after the results were known; decides nothing ---


def squares(z):
    """The numbers themselves and all their products with each other."""
    a, b = np.triu_indices(z.shape[1])
    return np.concatenate([z, z[:, a] * z[:, b]], axis=1)


def again(seed):
    """Is the weak `step` the fault of the recipe (averaging, penalty, one map for all levels), or of a straight line?

    averaged      the planned fit with all 768 numbers, at every penalty
    single        fitted on single question texts instead of card averages
    single, own   the same, one map per level
    squares       single texts, 64 rescaled numbers and their products: still one solve, no longer a straight line
    The penalty is chosen by top-1 on the tune rows, not by squared error; all penalties are kept.
    """
    cards = make_ladder(seed)
    table = make_table(cards, teacher_vectors(seed)[0])
    right, card, level = table["answer_id"], table["card"], table["level"]
    train, tune = np.flatnonzero(table["train"]), np.flatnonzero(table["tune"])
    basis = np.linalg.qr(table["answer_vectors"].T)[0]
    truth = table["answer_vectors"] @ basis
    first = np.unique(card[train], return_index=True)[1]
    averages = solved.average_cards(table["teacher"][train].astype(float), card[train])[1]
    card_weights = solved.equal_levels(level[train][first])
    mean, directions, spectrum = solved.pca(averages, card_weights)
    x = (table["teacher"] - mean) @ directions
    names = [cells_of(c) for c in cards]
    wanted = [n for n in sorted({n for one in names for n in one}) if "answer" not in n and "length" not in n]
    cells = {n: np.array([row for row, one in enumerate(card) if n in names[one]]) for n in wanted}
    # Added after the review: new pairs apart, by whether the scene has an object with a side it never had in training.
    lean = leaners(cards)
    has_leaner = np.array([c["level"] == 2 and bool(lean & objects_of(c)) for c in cards])[card]
    rows = cells[NEW_PAIR]
    cells[f"{NEW_PAIR} | no leaning object"] = rows[~has_leaner[rows]]
    cells[f"{NEW_PAIR} | with a leaning object"] = rows[has_leaner[rows]]

    def sweep(inputs, fit_inputs, fit_answers, weights, levels):
        products = solved.moments(fit_inputs, truth[fit_answers], weights)
        centre = weights @ truth[fit_answers] / weights.sum()
        rows, best = [], None
        for penalty in solved.PENALTIES:
            picked = solved.choose(solved.apply(solved.ridge(products, penalty), inputs), truth, centre)
            hit = picked == right
            tuned = np.mean([hit[tune][level[tune] == one].mean() for one in levels])
            scores = {n: float(hit[r].mean()) for n, r in cells.items() if int(n[0]) in levels}
            rows.append({"penalty": float(penalty), "tune": float(tuned), "cells": scores})
            if best is None or tuned > best["tune"]:
                best = rows[-1]
        return {"chosen": best, "all": rows}

    everything, single = [1, 2, 3], solved.equal_levels(level[train])
    result = {
        "averaged": sweep(x, (averages - mean) @ directions, right[train][first], card_weights, everything),
        "single": sweep(x, x[train], right[train], single, everything),
    }
    for one in everything:
        here = train[level[train] == one]
        result[f"single, own map for level {one}"] = sweep(x, x[here], right[here], np.ones(len(here)), [one])
    curved = squares(x[:, :MAIN] / np.sqrt(spectrum[:MAIN]))
    result["squares"] = sweep(curved, curved[train], right[train], single, everything)
    (OUT / f"again_seed{seed}.json").write_text(json.dumps(result, indent=1))
    for name, one in result.items():
        print(name, one["chosen"])


# --- a look at the saved answers, added after a review; decides nothing ---


NEW_PAIR = "2 | test_combination, new pair | on"
NEW_SIDE = "2 | test_combination, new object_side | on"


def objects_of(card):
    """The two objects of a level 2 card."""
    (first, _, second), = card["recipe"][0]
    return {first, second}


def places_of(card):
    """{(object, side)} of a level 2 card."""
    (first, side, second), = card["recipe"][0]
    return {(first, side), (second, OPPOSITE[side])}


def unseen_places(cards):
    """(object, side) combinations that no train card of level 2 has. These objects lean to their other sides in training."""
    def places(chosen):
        return set().union(*(places_of(card) for card in chosen))

    level_2 = [card for card in cards if card["level"] == 2]
    return places(level_2) - places(card for card in level_2 if card["split"] == "train")


def leaners(cards):
    return {name for name, _ in unseen_places(cards)}


def scene_text(card, number):
    """The text of an "on" question without the question itself."""
    asked = WORDINGS_2[card["wordings"][number]][1].format(on=ON[card["recipe"][1][1]])
    text = card["questions"][number]
    if not text.endswith(asked):
        raise ValueError(f"{text!r} does not end with {asked!r}")
    return text[: -len(asked)]


def favourite_share(pairs, picked):
    """Share of the answers that are the commonest answer of their pair."""
    return sum(Counter(picked[pairs == pair].tolist()).most_common(1)[0][1] for pair in np.unique(pairs)) / len(pairs)


def answer_changes(scenes, sides, picked):
    """Same scene and wording, asked for the opposite side: how often does the answer change?"""
    given = dict(zip(zip(scenes, sides), picked.tolist()))
    both = [(answer, given[scene, OPPOSITE[side]]) for (scene, side), answer in given.items() if side in ("left", "top")]
    return float(np.mean([one != other for one, other in both]))


def look(seed):
    cards = make_ladder(seed)
    with np.load(OUT / f"predictions_seed{seed}.npz") as file:  # opened lazily: only what is used is read
        wanted = ("texts", "card", "answer_id", "answers", "answer_vectors", "mean_answer", *WAYS)
        saved = {key: file[key] for key in wanted}
    right, card, truth = saved["answer_id"], saved["card"], saved["answer_vectors"]
    picked = {way: solved.choose(saved[way], truth, saved["mean_answer"]) for way in WAYS}
    rng = np.random.default_rng(seed)
    result = {}

    # Level 2, "on", new pair: a coin, or a favourite?
    triple = "3 | test_combination, new triple"
    cell = {name: np.array([name in cells_of(c) for c in cards])[card] for name in (NEW_PAIR, NEW_SIDE, triple)}
    rows = np.flatnonzero(cell[NEW_PAIR])
    objects = np.array([" ".join(sorted(objects_of(cards[c]))) for c in card[rows]])
    text_number = np.array([cards[card[row]]["questions"].index(saved["texts"][row]) for row in rows])
    scenes = [(cards[c]["recipe"][0], w) for c, w in zip(card[rows], text_number)]
    sides = [cards[c]["recipe"][1][1] for c in card[rows]]
    names = list(saved["answers"])
    coin = np.array([names.index(rng.choice(sorted(objects_of(cards[c])))) for c in card[rows]])
    players = {**{way: picked[way][rows] for way in WAYS}, "coin": coin, "perfect": right[rows]}
    result["new pair"] = {
        name: {"favourite share": favourite_share(objects, given),
               "answer changes with the side": answer_changes(scenes, sides, given)}
        for name, given in players.items()
    }
    # The two questions may state the scene in mirrored form. Only pairs of questions with the very same scene text:
    told = {(scene, side): scene_text(cards[c], w) for scene, side, c, w in zip(scenes, sides, card[rows], text_number)}
    same = np.array([told[scene, side] == told[scene, OPPOSITE[side]] for scene, side in zip(scenes, sides)])
    kept = np.flatnonzero(same)
    result["same scene text"] = {"texts": len(kept), **{
        name: answer_changes([scenes[i] for i in kept], [sides[i] for i in kept], given[kept]) for name, given in players.items()}}

    # Scenes with and without an object that lacks a side in training.
    lean = leaners(cards)
    train = [c for c in cards if c["level"] == 2 and c["split"] == "train"]
    here = [c for c in cards if NEW_PAIR in cells_of(c)]
    with_one = np.array([bool(lean & objects_of(cards[c])) for c in card[rows]])
    for name, flag in (("no leaning object", False), ("with a leaning object", True)):
        some = [c for c in here if bool(lean & objects_of(c)) == flag]
        same_kind = [c for c in train if c["recipe"][1][0] == "on"]
        result[name] = {
            "texts": int((with_one == flag).sum()),
            "word_bag": lazy_scores(train + some)[2, "test_combination"]["word_bag"],
            "word_bag_kind": lazy_scores(same_kind + some)[2, "test_combination"]["word_bag"],
            **{way: float((picked[way] == right)[rows[with_one == flag]].mean()) for way in WAYS},
        }

    # New object and side: is the right answer the object that was never there, or the other one?
    rows, unseen = np.flatnonzero(cell[NEW_SIDE]), unseen_places(cards)
    never = np.array([(cards[c]["answer"], cards[c]["recipe"][1][1]) in unseen for c in card[rows]])
    for name, flag in (("answer never seen on that side", True), ("answer is the other object", False)):
        result[name] = {"texts": int((never == flag).sum()),
                        **{way: float((picked[way] == right)[rows[never == flag]].mean()) for way in WAYS}}

    # New triples: two different "average vectors" for the cosine.
    rows = np.flatnonzero(cell[triple])
    level_3 = np.mean([truth[names.index(c["answer"])] for c in cards if c["level"] == 3 and c["split"] == "train"], 0)
    wanted = truth[right[rows]]
    result["cosine on new triples"] = {
        **{way: float(cosine_to(saved[way][rows], wanted).mean()) for way in WAYS},
        "average of the level 3 answers": float(cosine_to(np.tile(level_3, (len(rows), 1)), wanted).mean()),
        "average over all levels": float(cosine_to(np.tile(saved["mean_answer"], (len(rows), 1)), wanted).mean()),
    }
    (OUT / f"look_seed{seed}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


# --- decisions ---


def beats_twins(run, way, cell):
    return run["ways"][way]["cells"][cell]["top1"] > max(run["shuffled"][way][cell])


def kill_rule(runs):
    cell, result = "1 | test_wording", {}
    for way in WAYS:
        name, passed = f"{way}, k={MAIN}", []
        for run in runs:
            mine, average = run["ways"][name]["cells"][cell], run["others"]["average vector"]["cells"][cell]
            passed.append(mine["top1"] > average["top1"] and mine["cosine"] > average["cosine"]
                          and beats_twins(run, name, cell))
        result[way] = sum(passed)
    needed = min(SEEDS_NEEDED, len(runs))
    return {"seeds passed": result, "passed": all(n >= needed for n in result.values())}


def claims(runs, k=MAIN):
    result = {}
    for cell, players in BARS.items():
        for way in WAYS:
            name = f"{way}, k={k}"
            bars = [max(run["lazy"][cell][player] for player in players) for run in runs]
            gaps = np.array([run["ways"][name]["cells"][cell]["top1"] for run in runs]) - bars
            half = T_95 * gaps.std(ddof=1) / np.sqrt(len(gaps)) if len(gaps) == len(SEEDS) else float("nan")
            above_twins = sum(beats_twins(run, name, cell) for run in runs)
            result[f"{cell} || {way}"] = {
                "bar": float(np.mean(bars)), "gap": float(gaps.mean()), "low": float(gaps.mean() - half),
                "high": float(gaps.mean() + half), "seeds above all shuffles": above_twins,
                "above the lazy players": bool(gaps.mean() - half > 0 and above_twins >= SEEDS_NEEDED),
            }
    return result


def combine():
    runs = [json.loads((OUT / f"measures_seed{seed}.json").read_text()) for seed in SEEDS]
    result = {"kill_rule": kill_rule(runs), "claims": claims(runs),
              "follow_up": [json.loads((OUT / f"again_seed{seed}.json").read_text()) for seed in SEEDS],
              "look": [json.loads((OUT / f"look_seed{seed}.json").read_text()) for seed in SEEDS], "seeds": runs}
    RESULT.write_text(json.dumps(result, separators=(",", ":")) + "\n")  # large, so no line breaks
    print_tables(result)


def print_tables(result):
    runs = result["seeds"]

    def show(values):
        values = 100 * np.array(values)
        return f"{values.mean():.1f} ± {values.std(ddof=1):.1f}" if len(values) > 1 else f"{values[0]:.1f}"

    print(json.dumps(result["kill_rule"]))
    for name, claim in result["claims"].items():
        print(name, json.dumps(claim))
    print("\nfollow-up, decides nothing")
    for name in result["follow_up"][0]:
        chosen = [one[name]["chosen"] for one in result["follow_up"]]
        print(name, "penalties", [c["penalty"] for c in chosen])
        for cell in chosen[0]["cells"]:
            sweep = [[row["cells"][cell] for row in one[name]["all"]] for one in result["follow_up"]]
            print(f"   {cell}: {show([c['cells'][cell] for c in chosen])}, best penalty {100 * np.mean(sweep, 0).max():.1f}")
    print("\nlook, decides nothing")
    for name, rows in result["look"][0].items():
        print(name)
        for key, value in rows.items():
            for part in value if isinstance(value, dict) else [None]:
                values = [one[name][key] if part is None else one[name][key][part] for one in result["look"]]
                print(f"   {key} {part or ''}: mean {np.mean(values):.4g}, {min(values):.4g} to {max(values):.4g}")
    for run in runs:
        print("seed", run["seed"], run["models"], "straight", run["straight_penalty"])
    for cell in runs[0]["texts"]:
        print(f"\n### {cell}   cards {[r['cards'][cell] for r in runs]} texts {[r['texts'][cell] for r in runs]}")
        for player in runs[0]["lazy"][cell]:
            print(f"| lazy: {player} | {show([r['lazy'][cell][player] for r in runs])} |")
        for group in ("others", "ways"):
            for name in runs[0][group]:
                rows = [r[group][name]["cells"][cell] for r in runs]
                line = f"| {name} | {show([r['top1'] for r in rows])} |"
                if "cosine" in rows[0]:
                    line += f" cos {np.mean([r['cosine'] for r in rows]):.4f} |"
                if name in runs[0]["shuffled"]:
                    every = [r["shuffled"][name][cell] for r in runs]
                    line += f" shuffled {100 * np.mean(every):.1f} (max {100 * np.max(every):.1f}) |"
                if "names_one_of_the_two" in rows[0]:
                    line += f" one of the two {show([r['names_one_of_the_two'] for r in rows])} |"
                given = Counter()
                for r in rows:
                    given.update({a: s / len(rows) for a, s in r["given"].items()})
                print(line + " " + ", ".join(f"{a} {100 * s:.0f}" for a, s in given.most_common(3)))


def check():
    """A teacher that holds the answer in a straight line must pass, one with a random vector per text must fail."""
    cards = make_ladder(0)
    rng = np.random.default_rng(0)
    answers = {name: rng.normal(size=768) for name in sorted({card["answer"] for card in cards})}
    turn = np.linalg.qr(rng.normal(size=(768, 768)))[0]
    for kind in ("knows the answer", "random"):
        vectors = dict(answers)
        for card in cards:
            for text in card["questions"]:
                signal = answers[card["answer"]] @ turn if kind == "knows the answer" else 0
                vectors[text] = (signal + 0.5 * rng.normal(size=768)).astype(np.float32)
        numbers = measure(cards, vectors, 0, shuffles=3)[0]
        print(kind, json.dumps(kill_rule([numbers])))
        for cell in ("1 | test_wording", *BARS):
            print("  ", cell, {w: round(numbers["ways"][f"{w}, k=64"]["cells"][cell]["top1"], 3) for w in WAYS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["embed", "measure", "again", "look", "combine", "check"])
    parser.add_argument("--seed", type=int)
    arguments = parser.parse_args()
    if arguments.step in ("embed", "measure", "again", "look"):
        if arguments.seed is None:
            parser.error("--seed is needed")
        {"embed": embed, "measure": measure_seed, "again": again, "look": look}[arguments.step](arguments.seed)
    else:
        {"combine": combine, "check": check}[arguments.step]()
