"""J14: is the teacher good for anything? Objects that never occur in training.

    embed                       teacher vectors of all words (GPU, .venv-teacher-gpu)
    overfit                     32 real cards by heart, all arms (GPU)
    choose  --arm A --loss L    one try for the loss, seed 0, no held-out object of seed 0 is touched (GPU)
    copy    --loss L --seed S   check: can a new word pass through the core at all? (GPU)
    control --arm A             check: seed 0, the new words are practised as "lamp" -> lamp. Can the main cell be passed? (GPU)
    train   --arm A --seed S    the real run (GPU)
    measure --seed S            scores of one seed (CPU)
    combine                     five seeds -> notes/results/new-objects.json, and the tables on the screen (CPU)

Arms, one table of fixed vectors each, used for reading words AND for answers:
  teacher   EmbeddingGemma 2 vector of the single word
  random    Gaussian, same mean, covariance and length over all words, new draw per seed
  shuffled  teacher vectors, those of the 20 objects dealt to wrong objects; the other words keep theirs

THE RULES, written before the first real test score.

Main cell: level 2, "what is on the left?", both objects never seen in training. The answer is the closest of 23 vectors
(20 objects, left, right, cannot tell), and a tie is wrong. 95 % t intervals over the five folds, paired by fold.
Rule 1. "Relations carry over to new objects", per arm: main cell minus 50 % is above zero.
Rule 2. "The teacher's meaning helps": teacher minus random AND teacher minus shuffled are above zero in the main cell.
Kill criterion: rule 2 fails. Then stop, no extra arms.

Repairs of the brief, made before any score:
a. The cards treat all objects alike, so with the shuffled table the task is the same task with the objects renamed. The
   expected difference teacher minus shuffled is therefore zero, whatever the teacher knows, and rule 2 can hardly pass. Rule 2 stays
   and is applied as written. But the sentence of the brief, "in this world the teacher's space buys nothing over arbitrary
   fixed vectors", is about arbitrary vectors, so it is written only if teacher minus random is not above zero either.
   If only that difference is above zero, the sentence is: "the teacher's set of vectors helps, which object has which
   vector does not show, and could not show in this world".
b. Ordinary tune cards hold known objects only and cannot tell which loss is better for new ones. So for the choice of the
   loss, seed 0 also holds out the four objects of fold 1 and scores "on" questions about pairs of them.
   One loss for all arms: the higher mean of teacher and random. If the two means are within 2 points, "closer of the two"
   there decides in the same way, then the level 3 tune cards.
c. The ladder has almost no triples of four given objects. They are made with the ladder's own functions: all 4 triples,
   all 6 orders, each with left, right and cannot tell.

d. The floor. The copy check (seed 0, words alone, no question) ran before this was written: trained on 16 objects, no arm names any
   new word, 0 of 4 in all six tries. A new vector lies mostly outside the space the head has learned to answer in. So the
   main cell may be near zero in every arm, and then rule 2 fails without having compared anything.
   Rules 1 and 2 are still applied to the main cell as written, and that is the kill rule. Beside them the same two rules are
   applied to a second reading of the same texts, "closer of the two": is the guess closer to the right object than to the
   other one in the scene? Coin and any fixed choice per scene: 50 %. The second reading cannot rescue the kill rule.
   If every arm names one of the two objects in less than half of the main texts ("floor"), the main cell says only "new objects
   cannot be named", and the sentence about the arms is taken from the second reading.
"""
import argparse
import itertools
import json
import re
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jepa_play.cards import ladder
from jepa_play.cards.ladder import CANNOT_TELL, OPPOSITE, make_ladder
from jepa_play.cards.shapes import OBJECTS

OUT = ROOT / ".data" / "new_objects"
RESULT = ROOT / "notes" / "results" / "new-objects.json"
SEEDS = [0, 1, 2, 3, 4]
ARMS = ["teacher", "random", "shuffled"]
ANSWERS = [*OBJECTS, "left", "right", CANNOT_TELL]
FOLD_ORDER = np.random.default_rng(14).permutation(len(OBJECTS)).tolist()
LENGTH, MOST, K, LOG_PARTS = 48, 40_000, 4, 10
MAIN = "2 on | both new"

# J08's settings. Level 1 is gone, its 16 places went to level 2.
COMMON = {"steps": 40_000, "batch": (96, 160), "thinking": K, "dropout": 0.1, "weight_decay": 0.05, "rate": 1e-3, "temperature": 0.1}
LOSS = "mse"  # by `chosen_loss` from the four tries, before the first real score
COPY_STEPS = 4000


# --- words and vectors ---


def names():
    """All words of the level 2 and 3 cards of all seeds, plus the answer "cannot tell". The same list for every seed and arm."""
    # Same rule as core.split_words, which cannot be imported in the teacher's environment. A test compares them.
    words = {w for seed in SEEDS for c in make_ladder(seed) if c["level"] > 1 for text in c["questions"] for w in re.findall(r"[a-z]+|[^a-z\s]", text)}
    return sorted(words | set(ANSWERS))


def embed():
    from jepa_play.teachers import embed_text

    words = names()
    vectors, record = embed_text("embeddinggemma-2", words)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "words.npz", names=words, vectors=vectors, record=json.dumps(record))
    print(len(words), "words", record)


def load_words():
    with np.load(OUT / "words.npz") as file:
        words = file["names"].tolist()
        if words != names():
            raise ValueError("saved words are not those of the cards")
        return words, file["vectors"].astype(float)


def arm_vectors(arm, words, teacher, seed):
    from jepa_play import wordcore

    if arm == "teacher":
        return teacher
    if arm == "random":
        return wordcore.random_like(teacher, np.random.default_rng([14, seed, 1]))
    return wordcore.deal_wrong(teacher, [words.index(o) for o in OBJECTS], np.random.default_rng([14, seed, 2]))


# --- cards ---


def held_out(seed):
    return {OBJECTS[i] for i in FOLD_ORDER[4 * seed : 4 * seed + 4]}


def objects_of(card):
    return {name for first, _, second in card["recipe"][0] for name in (first, second)}


def new_triples(new, wordings, seed):
    """Level 3 cards about new objects only."""
    rng = np.random.default_rng([14, seed, 3])
    for three in itertools.combinations(sorted(new), 3):
        for order in itertools.permutations(three):
            turning = [("left", "right"), ("right", "left")][rng.integers(2)]
            for directions in (("left", "left"), ("right", "right"), turning):
                recipe, _, answer, _ = ladder._chain_card(order, directions)
                yield {"level": 3, "split": "new", "held_out": "objects", "recipe": recipe, "answer": answer, "wordings": wordings,
                       "questions": [ladder._question(3, recipe, w, rng) for w in wordings]}


def make_cards(seed, also_held=()):
    """{cell: cards}. "train" and "tune" hold no new object. Every cell uses the sentence forms of training only."""
    new = held_out(seed) | set(also_held)
    cells = {}
    for card in make_ladder(seed):
        if card["level"] == 1 or card["split"] in ("test_wording", "test_longer"):
            continue
        count = len(objects_of(card) & new)
        kind = f"2 {card['recipe'][1][0]}" if card["level"] == 2 else "3"
        if count == 0:
            if card["split"] in ("train", "tune"):
                cells.setdefault(card["split"], []).append(card)
            elif card["held_out"] in ("pair", "triple"):
                cells.setdefault(f"{kind} | all seen", []).append(card)
        elif card["level"] == 2 and objects_of(card) <= held_out(seed):
            cells.setdefault(f"{kind} | both new", []).append(card)
        elif card["level"] == 2 and not also_held and count == 1 and card["held_out"] != "object_side":
            cells.setdefault(f"{kind} | one new, answer {'new' if card['answer'] in new else 'seen'}", []).append(card)
        if also_held and card["level"] == 2 and objects_of(card) <= set(also_held):
            cells.setdefault(f"{kind} | both tune objects", []).append(card)
    wordings = next(c["wordings"] for c in cells["train"] if c["level"] == 3)
    cells["3 | all new"] = list(new_triples(held_out(seed), wordings, seed))
    return cells


def rows_of(cards, words):
    """(card number, wording place, text, word numbers, answer row) of every question text."""
    from jepa_play import core, wordcore

    number = {word: i + wordcore.FIRST for i, word in enumerate(words)}
    card = np.array([i for i, c in enumerate(cards) for _ in c["questions"]])
    place = np.array([w for c in cards for w in range(len(c["questions"]))])
    texts = [text for c in cards for text in c["questions"]]
    numbers = core.encode_words(texts, number, LENGTH)
    if (numbers == core.UNKNOWN).any():
        raise ValueError("a word without a vector")
    return card, place, texts, numbers, np.array([words.index(cards[i]["answer"]) for i in card])


def training_data(train, words, vectors, practise=()):
    """What wordcore.train_part needs. `practise`: words also trained alone, "lamp" -> lamp, as a first group."""
    from jepa_play import core, wordcore

    card, _, _, numbers, answer = rows_of(train, words)
    level = np.array([c["level"] for c in train])[card]
    known_words = np.unique(numbers[numbers >= wordcore.FIRST]) - wordcore.FIRST
    groups = [np.flatnonzero(level == 2), np.flatnonzero(level == 3)]
    if practise:
        rows = np.array([words.index(w) for w in practise])
        alone = np.zeros((len(rows), LENGTH), np.int32)
        alone[:, 0] = rows + wordcore.FIRST
        groups.insert(0, len(numbers) + np.arange(len(rows)))
        numbers, answer = np.concatenate([numbers, alone]), np.concatenate([answer, rows])
    if len(numbers) > MOST:
        raise ValueError(f"{len(numbers)} texts, room for {MOST}")
    filled, answer_id = np.full((MOST, LENGTH), core.PAD, np.int32), np.zeros(MOST, np.int32)
    filled[: len(numbers)], answer_id[: len(answer)] = numbers, answer
    known_answers = np.array([words.index(a) for a in sorted({c["answer"] for c in train})])
    return {"numbers": filled, "answer_id": answer_id, "inputs": wordcore.word_inputs(vectors, known_words),
            "targets": wordcore.answer_targets(vectors, known_answers),
            "rows": np.stack([np.resize(rows, MOST) for rows in groups]).astype(np.int32),
            "count": np.array([len(rows) for rows in groups], np.int32)}


def config_of(loss, **changes):
    from jepa_play.core import Config

    if loss not in ("mse", "infonce"):
        raise ValueError("the loss is not chosen yet")
    return Config(arm=loss, **{**COMMON, **changes})


# --- training ---


def pick(guess, targets, words):
    """Row of the chosen answer among ANSWERS by cosine, -1 for a tie."""
    from jepa_play import solved

    rows = np.array([words.index(a) for a in ANSWERS])
    best = solved.choose(guess, targets[rows], 0.0)
    return np.where(best >= 0, rows[best], -1)


def other_objects(cards, card, words):
    """Level 2: the row of the object that is in the scene but is not the answer."""
    return np.array([words.index(next(iter(objects_of(cards[c]) - {cards[c]["answer"]}))) for c in card])


def closer(guess, targets, right, other):
    """Is the guess closer (cosine) to the right object than to the other one of the scene? A tie is wrong."""
    unit = targets / np.linalg.norm(targets, axis=1, keepdims=True)
    return (np.asarray(guess, float) * (unit[right] - unit[other])).sum(1) > 0


def run_text(config, params, data, numbers):
    from jepa_play import core, wordcore

    return core.run_core(wordcore.as_core(config, params, data["inputs"]), numbers, (config.thinking,))[1][config.thinking]


def fit(config, data, key, watch=None):
    """Returns (params, log, seconds). `watch(params)` gives numbers for the log; it only ever sees tune cards."""
    import jax
    import jax.numpy as jnp

    from jepa_play import wordcore

    on_gpu = jax.tree.map(jnp.asarray, data)
    size, seconds, log = config.steps // LOG_PARTS, 0.0, []
    go = jax.jit(lambda p, s, d, first: wordcore.train_part(p, s, d, key, first, config, size))
    params, state = wordcore.start(config, key, data["inputs"].shape[1])
    for part in range(LOG_PARTS):
        clock = time.perf_counter()
        params, state, losses = go(params, state, on_gpu, part * size)
        losses = np.asarray(losses)
        seconds += time.perf_counter() - clock
        if not np.isfinite(losses).all():
            raise RuntimeError(f"NaN or infinity in the loss, part {part}")
        log.append({"step": (part + 1) * size, "loss": float(losses[-100:].mean()), **(watch(params) if watch else {})})
        print(json.dumps(log[-1]), flush=True)
    return params, log, seconds


def watcher(config, data, cells, words, which):
    sets = {}
    for cell in which:
        for kind in ("2 on", "2 of", "3"):
            some = [c for c in cells.get(cell, []) if (f"2 {c['recipe'][1][0]}" if c["level"] == 2 else "3") == kind]
            if some:
                card, _, _, numbers, right = rows_of(some, words)
                sets[f"{cell}, {kind}"] = numbers, right, other_objects(some, card, words) if kind[0] == "2" else None

    def watch(params):
        entry = {}
        for name, (numbers, right, other) in sets.items():
            guess = run_text(config, params, data, numbers)
            entry[name] = float((pick(guess, data["targets"], words) == right).mean())
            if other is not None:
                entry[f"{name}, closer of the two"] = float(closer(guess, data["targets"], right, other).mean())
        return entry

    return watch


def about_run():
    import jax

    stats = jax.devices()[0].memory_stats()
    return {"device": str(jax.devices()[0].device_kind), "peak_gb": stats["peak_bytes_in_use"] / 1e9 if stats else None}


def seed_key(seed):
    import jax

    return jax.random.key(1000 + seed)  # the start and the batches of a seed are the same for every arm


def overfit():
    import jax

    words, teacher = load_words()
    train = make_cards(0)["train"]
    rng = np.random.default_rng(0)
    some = [{**c, "questions": c["questions"][:1]} for level in (2, 3)
            for c in [[c for c in train if c["level"] == level][i] for i in rng.permutation(sum(c["level"] == level for c in train))[:16]]]
    for arm, loss in itertools.product(ARMS, ("mse", "infonce")):
        data = training_data(some, words, arm_vectors(arm, words, teacher, 0))
        config = config_of(loss, steps=1000, dropout=0.0, weight_decay=0.0)
        params, log, _ = fit(config, data, jax.random.key(0))
        _, _, _, numbers, right = rows_of(some, words)
        top = [float((pick(run_text(config, params, data, n), data["targets"], words) == right).mean()) for n in (numbers, np.roll(numbers, 1, 0))]
        print("OVERFIT", arm, loss, "right", top[0], "with swapped questions", top[1], flush=True)


def choose(arm, loss):
    words, teacher = load_words()
    cells = make_cards(0, also_held=held_out(1))
    data, config = training_data(cells["train"], words, arm_vectors(arm, words, teacher, 0)), config_of(loss)
    watch = watcher(config, data, {"tune": cells["tune"], "tune objects": cells["2 on | both tune objects"]}, words, ("tune", "tune objects"))
    _, log, seconds = fit(config, data, seed_key(0), watch)
    line = {"arm": arm, "loss": loss, "config": asdict(config), "seconds": seconds, **about_run(), "log": log}
    with open(OUT / "choice.jsonl", "a") as file:
        file.write(json.dumps(line) + "\n")


def chosen_loss(tries):
    """Repair b. `tries`: last log entries as {(arm, loss): entry}. The first score with means more than 2 points apart decides."""
    for key in ("tune objects, 2 on", "tune objects, 2 on, closer of the two", "tune, 3"):
        mean = {loss: np.mean([tries[arm, loss][key] for arm in ("teacher", "random")]) for loss in ("infonce", "mse")}
        if abs(mean["mse"] - mean["infonce"]) > 0.02:
            break
    return max(mean, key=mean.get)


def copy(loss, seed):
    """Words alone, "lamp" -> lamp. Trained on 16 objects, or on all training words; asked for the 4 new objects."""
    words, teacher = load_words()
    train, new = make_cards(seed)["train"], sorted(held_out(seed))
    seen = [o for o in OBJECTS if o not in new]
    for arm in ARMS:
        vectors = arm_vectors(arm, words, teacher, seed)
        numbers = training_data(train, words, vectors)["numbers"]
        everything = [words[i - 2] for i in np.unique(numbers[numbers >= 2])]
        for name, known in (("16 objects", seen), ("all training words", everything)):
            data = training_data(train, words, vectors, practise=known)
            data["rows"], data["count"] = data["rows"][:1], data["count"][:1]
            config = config_of(loss, steps=COPY_STEPS, batch=(256,))
            params, _, _ = fit(config, data, seed_key(seed))
            answers = {}
            for asked, group in (("new", new), ("seen", seen)):
                alone = np.zeros((len(group), LENGTH), np.int32)
                alone[:, 0] = [words.index(w) + 2 for w in group]
                picked = pick(run_text(config, params, data, alone), data["targets"], words)
                answers[asked] = {w: words[p] if p >= 0 else "(tie)" for w, p in zip(group, picked)}
            line = {"seed": seed, "arm": arm, "loss": loss, "practised": name, "words": len(known), "answers": answers,
                    **{f"{asked} right": float(np.mean([a == b for a, b in one.items()])) for asked, one in answers.items()}}
            print("COPY", json.dumps(line), flush=True)
            with open(OUT / "copy.jsonl", "a") as file:
                file.write(json.dumps(line) + "\n")


def train(arm, seed, control=False):
    words, teacher = load_words()
    vectors, cells = arm_vectors(arm, words, teacher, seed), make_cards(seed)
    data = training_data(cells["train"], words, vectors, practise=OBJECTS if control else ())
    config = config_of(LOSS, **({"batch": (16, 80, 160)} if control else {}))
    params, log, seconds = fit(config, data, seed_key(seed), watcher(config, data, cells, words, ("tune",)))
    saved = {}
    for cell, cards in cells.items():
        if cell == "train":
            continue
        _, _, texts, numbers, right = rows_of(cards, words)
        guess = run_text(config, params, data, numbers)
        saved |= {f"{cell}/texts": np.array(texts), f"{cell}/right": right, f"{cell}/guess": guess.astype(np.float16),
                  f"{cell}/picked": pick(guess, data["targets"], words)}
    import equinox as eqx

    name = f"{'control_' if control else ''}{arm}_seed{seed}"
    np.savez(OUT / f"{name}.npz", names=words, vectors=vectors, targets=data["targets"], **saved)
    eqx.tree_serialise_leaves(OUT / f"{name}.eqx", params)
    (OUT / f"{name}.json").write_text(json.dumps({"arm": arm, "seed": seed, "new objects": sorted(held_out(seed)), "config": asdict(config),
                                                  "seconds": seconds, **about_run(), "log": log}))
    print("DONE", name, "seconds", round(seconds), about_run())


# --- measuring, CPU ---


def lookups(train_rows, numbers, inputs):
    """Answer rows of the nearest training question. "in order": word by word at the same place. "bag": average word vector."""
    _, _, _, train_numbers, train_answer = train_rows
    used = max((train_numbers > 0).sum(1).max(), (numbers > 0).sum(1).max())  # the rest is padding everywhere
    train_numbers, numbers = train_numbers[:, :used], numbers[:, :used]
    u, s, _ = np.linalg.svd(inputs.astype(float), full_matrices=False)
    keep = s > 1e-6 * s[0]
    short = (u[:, keep] * s[keep]).astype(np.float32)  # same distances, fewer numbers

    def in_order(n):
        return short[n].reshape(len(n), -1)

    def bag(n):
        total = short[n].sum(1)
        return total / np.linalg.norm(total, axis=1, keepdims=True)

    result = {}
    for name, form in (("in order", in_order), ("bag", bag)):
        base, best = form(train_numbers), []
        size = (base**2).sum(1)
        for i in range(0, len(numbers), 500):
            best.append((size - 2 * form(numbers[i : i + 500]) @ base.T).argmin(1))
        result[name] = train_answer[np.concatenate(best)]
    return result


def describe(cell, cards, card, place, texts, picked, guess, right, words, targets, new):
    """What is answered, not only how often it is right."""
    given = [words[p] if p >= 0 else "(tie)" for p in picked]
    one = {"texts": len(right), "right": float((picked == right).mean()),
           "given": {a: n / len(right) for a, n in Counter(given).most_common(5)}}
    if cell.startswith("3"):
        one["right, by answer"] = {a: float((picked == right)[right == words.index(a)].mean()) for a in ("left", "right", CANNOT_TELL)}
        return one
    kinds = Counter()
    for answer, c, r in zip(given, card, right):
        kinds["right" if answer == words[r] else "the other object of the scene" if answer in objects_of(cards[c])
              else "a new object not in the scene" if answer in new else "a seen object not in the scene" if answer in OBJECTS
              else "a level 3 answer or tie"] += 1
    one["kinds"] = {k: n / len(right) for k, n in kinds.items()}
    one["names one of the two"] = one["kinds"].get("right", 0) + one["kinds"].get("the other object of the scene", 0)
    if guess is not None:
        one["closer of the two"] = float(closer(guess, targets, right, other_objects(cards, card, words)).mean())
    if " on " in f"{cell} ":
        # Pairs of texts that tell the same scene in the same words and ask for opposite sides.
        from experiments.solved_toddler import scene_text

        told = {(cards[c]["recipe"][0], w, cards[c]["recipe"][1][1], scene_text(cards[c], w)): p for c, w, p in zip(card, place, picked)}
        pairs = [(p, told.get((facts, w, OPPOSITE[side], text))) for (facts, w, side, text), p in told.items() if side in ("left", "top")]
        pairs = [(a, b) for a, b in pairs if b is not None]
        if pairs:
            one["answer changes with the side"] = {"pairs of texts": len(pairs), "share": float(np.mean([a != b for a, b in pairs]))}
    return one


def score_file(name, seed):
    cells = make_cards(seed)
    result = {}
    with np.load(OUT / f"{name}.npz") as file:
        words, targets = file["names"].tolist(), file["targets"]
        inputs = training_data(cells["train"], words, file["vectors"])["inputs"]
        train_rows = rows_of(cells["train"], words)
        for cell, cards in cells.items():
            if cell == "train":
                continue
            card, place, texts, numbers, right = rows_of(cards, words)
            if texts != file[f"{cell}/texts"].tolist() or (right != file[f"{cell}/right"]).any():
                raise ValueError(f"{name} was run on other cards")
            result[cell] = describe(cell, cards, card, place, texts, file[f"{cell}/picked"], file[f"{cell}/guess"], right, words, targets, held_out(seed))
            result[cell]["lookup"] = {way: describe(cell, cards, card, place, texts, picked, None, right, words, targets, held_out(seed))
                                      for way, picked in lookups(train_rows, numbers, inputs).items()}
    return result


def measure(seed):
    cells = make_cards(seed)
    result = {"seed": seed, "new objects": sorted(held_out(seed)), "cards": {cell: len(cards) for cell, cards in cells.items()},
              "training triples": len({frozenset(objects_of(c)) for c in cells["train"] if c["level"] == 3}),
              "one fact, 3 | all new": float(np.mean([ladder._partial_readers(c)[0] == c["answer"] for c in cells["3 | all new"]])),
              "scores": {arm: score_file(f"{arm}_seed{seed}", seed) for arm in ARMS},
              "runs": {arm: json.loads((OUT / f"{arm}_seed{seed}.json").read_text()) for arm in ARMS}}
    (OUT / f"measures_seed{seed}.json").write_text(json.dumps(result))
    print("measured seed", seed)


def interval(values):
    """Mean and 95 % t interval over the five folds."""
    values = np.asarray(values, float)
    if len(values) != len(SEEDS):
        raise ValueError(f"need {len(SEEDS)} folds, got {len(values)}")
    half = 2.776 * values.std(ddof=1) / np.sqrt(len(values))  # Student's t, 4 degrees of freedom
    return {"mean": float(values.mean()), "low": float(values.mean() - half), "high": float(values.mean() + half), "folds": values.tolist()}


def compare(scores):
    """Rules 1 and 2 on one reading. `scores`: {arm: five numbers}."""
    minus_coin = {arm: interval(np.subtract(scores[arm], 0.5)) for arm in ARMS}
    minus = {other: interval(np.subtract(scores["teacher"], scores[other])) for other in ("random", "shuffled")}
    above = {other: one["low"] > 0 for other, one in minus.items()}
    if all(above.values()):
        sentence = "the teacher's meaning helps"
    elif above["random"]:
        sentence = "the teacher's set of vectors helps, which object has which vector does not show, and could not show in this world"
    else:
        sentence = "in this world the teacher's space buys nothing over arbitrary fixed vectors"
    return {"rule 1, relations carry over to new objects": {arm: one["low"] > 0 for arm, one in minus_coin.items()},
            "minus 50 %": minus_coin, "teacher minus": minus, "rule 2, the teacher's meaning helps": all(above.values()), "sentence": sentence}


def decide(main, named, second):
    """The rules at the top. Each is {arm: five numbers} for the main cell: right, names one of the two, closer of the two."""
    first, other = compare(main), compare(second)
    floor = all(np.mean(named[arm]) < 0.5 for arm in ARMS)
    return {"kill rule passed": first["rule 2, the teacher's meaning helps"], "floor": floor, "main cell": first,
            "second reading, closer of the two": other, "sentence": other["sentence"] if floor else first["sentence"]}


def combine():
    runs = [json.loads((OUT / f"measures_seed{seed}.json").read_text()) for seed in SEEDS]
    decision = decide(*[{arm: [run["scores"][arm][MAIN][key] for run in runs] for arm in ARMS}
                        for key in ("right", "names one of the two", "closer of the two")])
    with np.load(OUT / "words.npz") as file:
        teacher = json.loads(str(file["record"]))
    result = {"decision": decision, "teacher": teacher, "folds": runs,
              "choice": [json.loads(line) for line in (OUT / "choice.jsonl").read_text().splitlines()],
              "copy": [json.loads(line) for line in (OUT / "copy.jsonl").read_text().splitlines()],
              "control": {arm: score_file(f"control_{arm}_seed0", 0) for arm in ARMS if (OUT / f"control_{arm}_seed0.npz").exists()}}
    RESULT.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    show(result)


def show(result):
    def line(values):
        return f"{100 * np.mean(values):.1f} [" + " ".join(f"{100 * v:.0f}" for v in values) + "]"

    print(json.dumps(result["decision"], indent=1))
    runs = result["folds"]
    for run in runs:
        print("fold", run["seed"], run["new objects"], run["cards"], "training triples", run["training triples"])
    for cell in runs[0]["scores"]["teacher"]:
        print(f"\n### {cell}")
        for arm in ARMS:
            ones = [run["scores"][arm][cell] for run in runs]
            print(f"{arm}: right {line([o['right'] for o in ones])}", end="")
            for key in ("names one of the two", "closer of the two"):
                if key in ones[0]:
                    print(f" | {key} {line([o[key] for o in ones])}", end="")
            if "answer changes with the side" in ones[0]:
                print(" | changes", line([o["answer changes with the side"]["share"] for o in ones]), end="")
            for way in ("in order", "bag"):
                print(f" | lookup {way} {line([o['lookup'][way]['right'] for o in ones])}", end="")
            print()
            for key in ("kinds", "right, by answer", "given"):
                if key in ones[0]:
                    total = Counter()
                    for o in ones:
                        total.update({a: v / len(ones) for a, v in o[key].items()})
                    print(f"    {key}: " + ", ".join(f"{a} {100 * v:.1f}" for a, v in total.most_common(6)))
    print("\nCOPY, words alone")
    for arm, practised in itertools.product(ARMS, ("16 objects", "all training words")):
        ones = sorted((o["seed"], o["new right"], o["seen right"]) for o in result["copy"] if (o["arm"], o["practised"], o["loss"]) == (arm, practised, LOSS))
        print(arm, practised, "new", line([o[1] for o in ones]), "seen", line([o[2] for o in ones]))
    print("\nCONTROL, seed 0, new words practised alone")
    for arm, cells in result["control"].items():
        print(arm, {cell: round(100 * one["right"], 1) for cell, one in cells.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", choices=["embed", "overfit", "choose", "copy", "control", "train", "measure", "combine"])
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--loss", choices=["mse", "infonce"])
    parser.add_argument("--seed", type=int, choices=SEEDS)
    a = parser.parse_args()
    needed = {"choose": ("arm", "loss"), "copy": ("loss", "seed"), "control": ("arm",), "train": ("arm", "seed"), "measure": ("seed",)}.get(a.job, ())
    if any(getattr(a, name) is None for name in needed):
        parser.error(f"{a.job} needs " + ", ".join("--" + name for name in needed))
    if a.job == "control":
        train(a.arm, 0, control=True)
    else:
        globals()[a.job](*[getattr(a, name) for name in needed])
