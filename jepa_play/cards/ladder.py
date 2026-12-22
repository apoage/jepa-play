"""Question and answer cards for levels 1 to 3 of ideas/06: association, relation, deduction.

A card is a dict:
  level            1, 2 or 3
  split            "train", "tune", "test_wording", "test_combination" or "test_longer"
  held_out         what is new on a test card: "wording", "pair", "object_side", "triple", "length"; else ""
  recipe           (facts, ask) in one normal form, see below
  questions        the same question in several wordings
  wordings         ids of those wordings, positions in WORDINGS_1, WORDINGS_2 or WORDINGS_3
  question_picture picture recipe, or None (only level 2 has one)
  answer           text
  answer_picture   picture recipe
A picture recipe is a tuple of (object, centre_x, centre_y, width); draw_picture() turns it into pixels.

Normal form: a fact is (a, "left", b) or (a, "top", b), never "right" or "bottom", and facts are sorted.
So "A left of B" and "B right of A" are one fact. The ask is one of
  ("goes with", cue)      level 1
  ("on", side)            level 2: what is on the left?
  ("of", side, object)    level 2: what is left of the ball?
  ("where", x, y)         level 3: where is x from y?

Every wording picks at random which way round a fact is said, and in which order the facts come.
"""
import itertools
import re
from collections import Counter

import numpy as np

from jepa_play.cards.shapes import OBJECTS, draw_object

CANNOT_TELL = "cannot tell"
OPPOSITE = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}
OF = {"left": "left of", "right": "right of", "top": "above", "bottom": "below"}
ON = {"left": "on the left", "right": "on the right", "top": "at the top", "bottom": "at the bottom"}
PLACE = {"left": (0.25, 0.5), "right": (0.75, 0.5), "top": (0.5, 0.25), "bottom": (0.5, 0.75)}
WIDTH = 0.37  # two objects side by side do not touch

HELD_OUT_WORDINGS = 6  # of the 20 per level

# Level 2. 20 objects make 19 rounds of 10 pairs; in each round every object appears once.
# Rounds not named here (12 of them) are for training.
TUNE_ROUNDS, TEST_ROUNDS = 3, 4
HELD_OUT_PER_SIDE = 2  # (object, side) combinations, each with another object

# Level 3. Number of object sets; every set gets two cards for each of the three answers.
TRIPLES = {"train": 120, "tune": 30, "test_combination": 60}
LONGER_SETS = 40  # for each of the lengths 4 and 5

# cue: (answer, object to draw). There is no paddle in shapes.py, so pong is drawn as its ball.
PAIRS = {
    "ping": ("pong", "ball"), "wish": ("star", "star"), "kick": ("ball", "ball"), "finger": ("ring", "ring"),
    "love": ("heart", "heart"), "roof": ("house", "house"), "forest": ("tree", "tree"), "plus": ("cross", "cross"),
    "toadstool": ("mushroom", "mushroom"), "rain": ("umbrella", "umbrella"), "ding": ("bell", "bell"),
    "king": ("crown", "crown"), "climb": ("ladder", "ladder"), "sky": ("cloud", "cloud"),
    "sand": ("hourglass", "hourglass"), "harbour": ("anchor", "anchor"), "sail": ("boat", "boat"),
    "nail": ("hammer", "hammer"), "night": ("lamp", "lamp"), "meow": ("cat", "cat"), "winter": ("snowman", "snowman"),
}

WORDINGS_1 = [
    "{cue}", "what goes with {cue}?", "i say {cue}, you say", "{cue} makes me think of", "{cue} and then?",
    "which word belongs to {cue}?", "name the partner of {cue}.", "complete the pair: {cue}", "{cue} is linked to what?",
    "tell me the match for {cue}.", "if you hear {cue}, answer with", "what comes to mind after {cue}?",
    "find the friend of {cue}.", "{cue} calls for", "what do you connect with {cue}?", "the other half of {cue} is",
    "reply to {cue}.", "when someone shouts {cue}, what do you shout back?", "{cue} reminds people of which thing?",
    "give the usual answer to {cue}.",
]

# (scene, question about a side, question about an object). a and b are the two objects, in random order.
WORDINGS_2 = [
    ("{a} {a_side}, {b} {b_side}.", "what is {on}?", "what is {of} the {ref}?"),
    ("the {a} is {of_a} the {b}.", "what is {on}?", "what is {of} the {ref}?"),
    ("there is a picture with the {a} {a_on} and the {b} {b_on}.", "which object is {on}?", "which object is {of} the {ref}?"),
    ("i see the {a} {of_a} the {b}.", "what do i see {on}?", "what do i see {of} the {ref}?"),
    ("{a_on} is the {a}, {b_on} is the {b}.", "name the thing {on}.", "name the thing {of} the {ref}."),
    ("the {a} sits {of_a} the {b}.", "what sits {on}?", "what sits {of} the {ref}?"),
    ("the {a} was put {a_on} and the {b} {b_on}.", "what was put {on}?", "what was put {of} the {ref}?"),
    ("someone placed the {a} {of_a} the {b}.", "tell me what is {on}.", "tell me what is {of} the {ref}."),
    ("{a_side}: {a}. {b_side}: {b}.", "{on}, there is which object?", "{of} the {ref}, there is which object?"),
    ("you can find the {a} {of_a} the {b}.", "what can you find {on}?", "what can you find {of} the {ref}?"),
    ("the {a} stands {a_on} while the {b} stands {b_on}.", "who stands {on}?", "who stands {of} the {ref}?"),
    ("look, the {a} is {of_a} the {b}!", "can you say what is {on}?", "can you say what is {of} the {ref}?"),
    ("we have two things, the {a} {a_on} and the {b} {b_on}.", "which one is {on}?", "which one is {of} the {ref}?"),
    ("the {a} has its place {of_a} the {b}.", "what has its place {on}?", "what has its place {of} the {ref}?"),
    ("the {a} appears {a_on}, and the {b} appears {b_on}.", "what appears {on}?", "what appears {of} the {ref}?"),
    ("imagine the {a} {of_a} the {b}.", "what would be {on}?", "what would be {of} the {ref}?"),
    ("they drew the {a} {a_on} and the {b} {b_on}.", "what did they draw {on}?", "what did they draw {of} the {ref}?"),
    ("the {a} lies {of_a} the {b}.", "point to the object {on}.", "point to the object {of} the {ref}."),
    ("{a_on} you get the {a}, {b_on} you get the {b}.", "what do you get {on}?", "what do you get {of} the {ref}?"),
    ("in this scene the {a} is shown {of_a} the {b}.", "what is shown {on}?", "what is shown {of} the {ref}?"),
]

# (one fact, glue between facts, question).
WORDINGS_3 = [
    ("the {a} is {of} the {b}", ", ", "where is the {x} from the {y}?"),
    ("{a} {of} {b}", ", ", "where is the {x} from the {y}?"),
    ("the {a} is {of} the {b}", " and ", "on which side of the {y} is the {x}?"),
    ("the {a} sits {of} the {b}", ", ", "seen from the {y}, where is the {x}?"),
    ("i put the {a} {of} the {b}", ", then ", "so where is the {x} compared to the {y}?"),
    ("{of} the {b} is the {a}", ", ", "where is the {x} relative to the {y}?"),
    ("the {a} stands {of} the {b}", "; ", "standing at the {y}, which way is the {x}?"),
    ("we know the {a} is {of} the {b}", ", ", "what side of the {y} is the {x} on?"),
    ("the {a} can be found {of} the {b}", ", ", "if you start at the {y}, in what direction is the {x}?"),
    ("someone placed the {a} {of} the {b}", ", ", "please tell me where is the {x} from the {y}."),
    ("{of} the {b} you see the {a}", ", ", "looking from the {y}, where is the {x}?"),
    ("the {a} lies {of} the {b}", " while ", "which direction is the {x} from the {y}?"),
    ("the {a} was drawn {of} the {b}", ", ", "how is the {x} placed relative to the {y}?"),
    ("the {a} has its place {of} the {b}", ", ", "where is the {x} when seen from the {y}?"),
    ("it is said that the {a} is {of} the {b}", ", ", "can you say where is the {x} from the {y}?"),
    ("they moved the {a} {of} the {b}", ", ", "after that, where is the {x} from the {y}?"),
    ("the {a} appears {of} the {b}", ", ", "with the {y} as the centre, where is the {x}?"),
    ("imagine the {a} {of} the {b}", ", also ", "then where is the {x} from the {y}?"),
    ("a clue: the {a} is {of} the {b}", ", ", "to which side of the {y} is the {x}?"),
    ("the {a} goes {of} the {b}", ", ", "in relation to the {y}, where is the {x}?"),
]


def normal_form(facts):
    """Facts as (a, side, b) in any direction and order -> sorted, using only "left" and "top"."""
    return tuple(sorted((a, side, b) if side in ("left", "top") else (b, OPPOSITE[side], a) for a, side, b in facts))


def draw_picture(picture, size):
    """A picture recipe as (size, size) uint8. An empty recipe is black."""
    pixels = np.zeros((size, size), np.uint8)
    for name, x, y, width in picture:
        pixels = np.maximum(pixels, draw_object(name, size, x, y, width))
    return pixels


def _at(name, side):
    return (name, *PLACE[side], WIDTH)


def _said(fact, rng):
    """The fact itself or its mirrored statement, half of the time each."""
    a, side, b = fact
    return fact if rng.random() < 0.5 else (b, OPPOSITE[side], a)


def _question(level, recipe, wording, rng):
    facts, ask = recipe
    if level == 1:
        return WORDINGS_1[wording].format(cue=ask[1])
    if level == 2:
        scene, ask_on, ask_of = WORDINGS_2[wording]
        a, side, b = _said(facts[0], rng)
        other = OPPOSITE[side]
        scene = scene.format(a=a, b=b, of_a=OF[side], a_on=ON[side], b_on=ON[other], a_side=side, b_side=other)
        if ask[0] == "on":
            return f"{scene} {ask_on.format(on=ON[ask[1]])}"
        return f"{scene} {ask_of.format(of=OF[ask[1]], ref=ask[2])}"
    one_fact, glue, ask_where = WORDINGS_3[wording]
    said = [_said(facts[i], rng) for i in rng.permutation(len(facts))]
    told = glue.join(one_fact.format(a=a, of=OF[side], b=b) for a, side, b in said)
    return f"{told}. {ask_where.format(x=ask[1], y=ask[2])}"


def _association(cue):
    answer, drawing = PAIRS[cue]
    return ((), ("goes with", cue)), None, answer, ((drawing, 0.5, 0.5, WIDTH),)


def _scene_cards(first, side, second):
    """All four questions about "first is left of second" (or on top of it). Yields card contents."""
    facts = normal_form([(first, side, second)])
    places = {side: first, OPPOSITE[side]: second}
    picture = tuple(_at(name, s) for s, name in places.items())
    for s, name in places.items():
        for ask in (("on", s), ("of", s, places[OPPOSITE[s]])):
            yield (facts, ask), picture, name, (_at(name, s),)


def _chain_card(order, directions):
    """order[i] is directions[i] ("left" or "right") of order[i + 1]. Asks for the two ends."""
    facts = normal_form(zip(order, directions, order[1:]))
    x, y = order[0], order[-1]
    if len(set(directions)) > 1:  # the chain turns round, so both orders of x and y are possible
        return (facts, ("where", x, y)), None, CANNOT_TELL, ()
    side = directions[0]
    return (facts, ("where", x, y)), None, side, (_at(x, side), _at(y, OPPOSITE[side]))


def _rounds(rng):
    """19 rounds of 10 pairs (round-robin tournament): every pair once, every object once per round."""
    names = [OBJECTS[i] for i in rng.permutation(len(OBJECTS))]
    fixed, circle = names[0], names[1:]
    rounds = []
    for r in range(len(circle)):
        turned = circle[r:] + circle[:r]
        line = [fixed] + turned
        rounds.append([frozenset((line[i], line[-1 - i])) for i in range(len(line) // 2)])
    return [rounds[i] for i in rng.permutation(len(rounds))]


def _level_2(rng, rounds):
    """Yields (split, held_out, contents)."""
    split_of = {}
    for i, pairs in enumerate(rounds):
        split = "test_combination" if i < TEST_ROUNDS else "tune" if i < TEST_ROUNDS + TUNE_ROUNDS else "train"
        split_of.update({pair: split for pair in pairs})
    names = [OBJECTS[i] for i in rng.permutation(len(OBJECTS))]
    held_combinations = {(names[i], side) for i, side in enumerate(list(OPPOSITE) * HELD_OUT_PER_SIDE)}

    for pair, split in split_of.items():
        for (first, second), side in itertools.product(itertools.permutations(sorted(pair)), ("left", "top")):
            held = (first, side) in held_combinations or (second, OPPOSITE[side]) in held_combinations
            if held and split != "train":
                continue  # change only one thing at a time: a new pair or a new combination
            for contents in _scene_cards(first, side, second):
                if held:
                    yield "test_combination", "object_side", contents
                else:
                    yield split, "pair" if split == "test_combination" else "", contents


def _level_3(rng, new_pairs):
    """Yields (split, held_out, contents). No chain contains two objects that are a held-out pair of level 2."""
    def object_sets(size, count):
        pool = [names for names in itertools.combinations(OBJECTS, size)
                if not any(frozenset(pair) in new_pairs for pair in itertools.combinations(names, 2))]
        if len(pool) < count:
            raise ValueError(f"only {len(pool)} sets of {size} objects, need {count}")
        return [pool[i] for i in rng.permutation(len(pool))[:count]]

    def cards_about(names):
        orders = list(itertools.permutations(names))
        links = len(names) - 1
        turning = [d for d in itertools.product(("left", "right"), repeat=links) if len(set(d)) > 1]
        # Each question gets all three answers, so it cannot be answered without reading the facts.
        for i in rng.permutation(len(orders))[:2]:
            for kind in ("left", "right", CANNOT_TELL):
                directions = turning[rng.integers(len(turning))] if kind == CANNOT_TELL else (kind,) * links
                yield _chain_card(orders[i], directions)

    triples = object_sets(3, sum(TRIPLES.values()))
    for split, count in TRIPLES.items():
        for names in triples[:count]:
            for contents in cards_about(names):
                yield split, "triple" if split == "test_combination" else "", contents
        triples = triples[count:]
    for size in (4, 5):
        for names in object_sets(size, LONGER_SETS):
            for contents in cards_about(names):
                yield "test_longer", "length", contents


def make_ladder(seed):
    """All cards as a list of dicts, see the top of this file.

    Every seed holds out other wordings, pairs, combinations and triples. Level 1 always has the same pairs.
    Tune, test_combination and test_longer use the wordings of train, so only one thing is new on each.
    test_wording repeats every train recipe in the held-out wordings. Level 1 has only train and test_wording,
    because an unseen association cannot be answered.
    """
    rng = np.random.default_rng(seed)
    rounds = _rounds(rng)
    new_pairs = set().union(*rounds[:TEST_ROUNDS])
    contents_of = {
        1: [("train", "", _association(cue)) for cue in PAIRS],
        2: list(_level_2(rng, rounds)),
        3: list(_level_3(rng, new_pairs)),
    }
    cards = []

    def add(level, split, held_out, contents, wordings):
        recipe, question_picture, answer, answer_picture = contents
        cards.append({
            "level": level, "split": split, "held_out": held_out, "recipe": recipe,
            "questions": [_question(level, recipe, w, rng) for w in wordings], "wordings": wordings,
            "question_picture": question_picture, "answer": answer, "answer_picture": answer_picture,
        })

    for level, contents_list in contents_of.items():
        order = rng.permutation(20).tolist()
        new, known = sorted(order[:HELD_OUT_WORDINGS]), sorted(order[HELD_OUT_WORDINGS:])
        for split, held_out, contents in contents_list:
            add(level, split, held_out, contents, known)
            if split == "train":
                add(level, "test_wording", "wording", contents, new)
    return cards


def _bag(text):
    return Counter(re.findall(r"[a-z]+", text))


def _bag_features(texts, vocabulary):
    """Per word: is it there, and is it there more than once. Plus a constant. Word order is gone."""
    column = {word: i for i, word in enumerate(vocabulary)}
    features = np.zeros((len(texts), 2 * len(column) + 1))
    features[:, -1] = 1
    for row, text in enumerate(texts):
        for word, count in _bag(text).items():
            if word in column:
                features[row, column[word]] = 1
                features[row, len(column) + column[word]] = count > 1
    return features


def _partial_readers(card):
    """Level 3 answers from the fact about x alone, and from the facts about x and y without those between."""
    facts, (_, x, y) = card["recipe"]
    x_side, = ["left" if a == x else "right" for a, _, b in facts if x in (a, b)]
    y_side, = ["left" if b == y else "right" for a, _, b in facts if y in (a, b)]
    return x_side, x_side if x_side == y_side else CANNOT_TELL


def lazy_scores(cards):
    """What answers without understanding score, as {(level, split): {...}}. Fitted on the train cards given.

    commonest: always the commonest train answer of the level.
    word_bag: ridge regression from the question's words, without their order, to the answer.
    chance: one divided by the number of different train answers of the level.
    Level 2 has a real shortcut: with two objects, "what is right of the ball?" is always the other one. Look at
    the ("on", side) questions apart from the ("of", side, object) questions there.
    Level 3 has two more, not fitted, that read only some of the facts:
    one_fact: repeat the fact about x. Right on 2/3 of the cards.
    end_facts: use the facts about x and about y, ignore those between. This is the whole task for a triple,
    but on test_longer it is a shortcut worth almost 90 %. A model must beat it there to have read the whole chain.
    Scores are fractions of question texts. Pass a filtered list (keep the train cards) to look at one kind of card.
    """
    scores = {}
    for level in sorted({card["level"] for card in cards}):
        rows = {}
        for card in cards:
            if card["level"] == level:
                rows.setdefault(card["split"], []).extend((text, card["answer"]) for text in card["questions"])
        if "train" not in rows:
            raise ValueError(f"level {level} has no train cards")
        texts, answers = zip(*rows["train"])
        names = sorted(set(answers))
        commonest = Counter(answers).most_common(1)[0][0]
        vocabulary = sorted(set().union(*(_bag(text) for text in texts)))
        x = _bag_features(texts, vocabulary)
        y = np.array([[answer == name for name in names] for answer in answers], float)
        weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)
        for split, pairs in rows.items():
            texts, answers = zip(*pairs)
            guesses = (_bag_features(texts, vocabulary) @ weights).argmax(1)
            scores[level, split] = {
                "chance": 1 / len(names),
                "commonest": float(np.mean([answer == commonest for answer in answers])),
                "word_bag": float(np.mean([names[g] == answer for g, answer in zip(guesses, answers)])),
            }
        if level == 3:
            for split in rows:
                chains = [card for card in cards if card["level"] == 3 and card["split"] == split]
                right = [[guess == card["answer"] for guess in _partial_readers(card)] for card in chains
                         for _ in card["questions"]]
                scores[level, split].update(zip(("one_fact", "end_facts"), np.mean(right, 0).tolist()))
    return scores
