"""The world of M4: a seeded generator for the corpus every larger core trains on.

Every factor has an id, so held-out sets are exact and the leakage checker in `corpus.py` works on ids alone:

  object     a position in `OBJECTS`: ids 0 to 19 are the twenty objects of cards/shapes.py, 20 to 29 are ten
             cheap new ones
  side       0 left, 1 right, 2 top, 3 bottom; a fact is stored in normal form with "left" or "top" only
  form       a wording template id, an index into `TEMPLATES`. It decides the wording and nothing else.
             Ids 0 to 23 are level 2 forms, 24 to 47 are chain forms.
  chain      the objects of one line, in order, and the direction of every step. Straight chains have one
             direction; turning chains change direction and their answer is "cannot tell".
  length     the number of facts told: 1 is level 2, 2 is level 3, 3 and 4 are the longer chains
  label      0 answerable, 1 a fact is missing, 2 contradictory facts
  role       where an object sits in its chain: an end or in the middle

A recipe is `(facts, ask)`, as in cards/ladder.py: a fact is (a, side, b) with a side of "left" or "top"
only, and facts are sorted. The ask is ("where", x, y) for a chain and ("on", side) or ("of", side, ref)
at length 1. Facts are said in random order and each is mirrored half the time; that is not part of the form.

The split plan (which forms, objects, pairs and sets are held out) is drawn from the seed before anything
is worded or embedded, and only `dev` may be looked at while a model is tuned. Each eval split changes one thing:

  train              train objects, train forms, train pairs and train triples, lengths 1 and 2, answerable,
                     plus a fixed share of missing-fact and contradiction items, and a share drawn as pictures
  dev                the dev half of the pools, recipes train does not use; answerable, missing and contradictory,
                     and pictures; one half of its answerable items in the held-out forms (the G6 cell)
  eval_known         the eval half of the pools, recipes train does not use, train forms; the J08 cells at scale
  eval_new_wording   training recipes in the held-out forms
  eval_new_pair      length 1, pairs of train objects that train never puts together, in train forms
  eval_new_object    length 1, held-out objects with train objects, in train forms (transfer to new things); one third
                     ask a side, two thirds an object
  eval_new_triple    length 2, triples of train objects that train never puts together
  eval_longer_chains lengths 3 and 4, one and two links longer than in train, train objects; half in train
                     forms and half in held-out forms (the G6 sub-cell)
  eval_transfer      length 2, held-out objects inside a chain with train objects
  eval_missing       length 2 with one fact left out (label 1) and contradictions (label 2)
  eval_pictures      length 1 as a picture input: two thirds ask an object, one third a side (input_kind 1)

Two rules hold everywhere and are tested (M4R, change 1 and 4):

- **Both orientations.** For every pair, both objects take both places: of the sixteen level 2 asks of a pair,
  half put the name-sorted first object on the left or top and half the other. A reader of the names' order
  that ignores the facts scores at chance. J08 drew both orders too (`cards/ladder.py`, `_level_2`).
- **No label phrases.** Nothing in the text says whether a fact is missing or contradicted. The label is what
  the solver says, and the number of facts alone does not give it: one-fact "where" items are answerable.

Sizes: `SIZES["small"]` is the local build, `SIZES["full"]` the corpus for the 16M to 250M cores. Both use the
same plan for a seed.
"""
import itertools
import math

import numpy as np

from jepa_play.cards.shapes import DRAWERS as _OLD_DRAWERS, OBJECTS as _OLD_OBJECTS, Pen, draw_object

CANNOT_TELL = "cannot tell"
SIDES = ["left", "right", "top", "bottom"]
OPPOSITE = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}
OF = {"left": "left of", "right": "right of", "top": "above", "bottom": "below"}
ON = {"left": "on the left", "right": "on the right", "top": "at the top", "bottom": "at the bottom"}
PLACE = {"left": (0.25, 0.5), "right": (0.75, 0.5), "top": (0.5, 0.25), "bottom": (0.5, 0.75)}
WIDTH = 0.37  # two objects side by side do not touch
AXIS = {"left": 0, "right": 0, "top": 1, "bottom": 1}

SPLITS = ("train", "dev", "eval_known", "eval_new_wording", "eval_new_pair", "eval_new_object", "eval_new_triple",
          "eval_longer_chains", "eval_transfer", "eval_missing", "eval_pictures")
ANSWERABLE, MISSING, CONTRADICTION = 0, 1, 2
LEVEL_OF_LENGTH = {1: 2, 2: 3, 3: 4, 4: 4}
# the words that go with a picture input: two object asks and the side ask (M4R answer 4, G5), none with the answer
PICTURE_QUESTION = ("what is {on}?", "what is {of} the {ref}?", "where is the {x} from the {y}?")
# An answerable one-fact "where" item (M4R, change 4): a single fact said in a chain form, asked "where is a
# from b?", which answers a side. Without it, one fact in the text meant "answerable object" and two facts
# meant "cannot tell" (a missing-fact item), so the fact count alone gave the label away.
ONE_FACT_WHERE_SHARE = 0.25  # share of train's and dev's level 2 text items that ask "where" instead of "on" or "of"


# --- ten more objects, cheap to draw: closed shapes from a few polygons and discs ---

def _triangle(pen):
    pen.polygon((0, -1), (-0.95, 0.85), (0.95, 0.85))


def _square(pen):
    pen.box(-0.8, -0.8, 0.8, 0.8)


def _diamond(pen):
    pen.polygon((0, -1), (-0.8, 0), (0, 1), (0.8, 0))


def _hexagon(pen):
    pen.polygon(*[(0.9 * math.sin(i * math.pi / 3), -0.9 * math.cos(i * math.pi / 3)) for i in range(6)])


def _cup(pen):
    pen.box(-0.7, -0.6, 0.7, 0.85)
    pen.box(-0.3, -0.95, 0.3, -0.6, ink=0)
    pen.disc(0.7, -0.1, 0.32, ink=0)
    pen.disc(0.7, -0.1, 0.18)


def _key(pen):
    pen.disc(-0.45, 0, 0.42)
    pen.disc(-0.45, 0, 0.2, ink=0)
    pen.box(0, -0.09, 0.95, 0.09)
    pen.box(0.6, 0.09, 0.75, 0.4)
    pen.box(0.85, 0.09, 0.95, 0.3)


def _flower(pen):
    for x, y in ((0, -0.5), (0.5, 0), (0, 0.5), (-0.5, 0)):
        pen.disc(x, y, 0.42)
    pen.disc(0, 0, 0.36, ink=0)
    pen.disc(0, 0, 0.22)


def _arrow(pen):
    pen.polygon((0, -1), (0.9, -0.1), (0.35, -0.1), (0.35, 1), (-0.35, 1), (-0.35, -0.1), (-0.9, -0.1))


def _moon(pen):
    pen.disc(0, 0, 0.95)
    pen.disc(0.42, -0.1, 0.78, ink=0)


def _candle(pen):
    pen.box(-0.45, -0.55, 0.45, 0.95)
    pen.polygon((0, -1.0), (0.22, -0.6), (-0.22, -0.6))


NEW_DRAWERS = {
    "triangle": _triangle, "square": _square, "diamond": _diamond, "hexagon": _hexagon, "cup": _cup,
    "key": _key, "flower": _flower, "arrow": _arrow, "moon": _moon, "candle": _candle,
}
DRAWERS = {**_OLD_DRAWERS, **NEW_DRAWERS}
OBJECTS = [*_OLD_OBJECTS, *NEW_DRAWERS]  # an object id is a position in this list
OLD_COUNT = len(_OLD_OBJECTS)


# --- wording templates. A form id is an index into TEMPLATES. ---
# A level 2 template is (scene, question "on", question "of"). A chain template is (one fact, glue, question).
# Ids 0 to 19 of each group are the ladder's templates; 20 to 23 are new, so held-out forms exist beyond the ladder.

TEMPLATES_2 = [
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
    ("the {a} stands {of_a} the {b} while the {b} stands {b_on}.", "who stands {on}?", "who stands {of} the {ref}?"),
    ("look, the {a} is {of_a} the {b}!", "can you say what is {on}?", "can you say what is {of} the {ref}?"),
    ("we have two things, the {a} {a_on} and the {b} {b_on}.", "which one is {on}?", "which one is {of} the {ref}?"),
    ("the {a} has its place {of_a} the {b}.", "what has its place {on}?", "what has its place {of} the {ref}?"),
    ("the {a} appears {a_on}, and the {b} appears {b_on}.", "what appears {on}?", "what appears {of} the {ref}?"),
    ("imagine the {a} {of_a} the {b}.", "what would be {on}?", "what would be {of} the {ref}?"),
    ("they drew the {a} {a_on} and the {b} {b_on}.", "what did they draw {on}?", "what did they draw {of} the {ref}?"),
    ("the {a} lies {of_a} the {b}.", "point to the object {on}.", "point to the object {of} the {ref}."),
    ("{a_on} you get the {a}, {b_on} you get the {b}.", "what do you get {on}?", "what do you get {of} the {ref}?"),
    ("in this scene the {a} is shown {of_a} the {b}.", "what is shown {on}?", "what is shown {of} the {ref}?"),
    ("{a} is {a_on}; {b} is {b_on}.", "which one is {on}?", "which one is {of} the {ref}?"),
    ("a {a} sits {a_on}, and a {b} sits {b_on}.", "which is {on}?", "which is {of} the {ref}?"),
    ("the {b} is {of_b} the {a}.", "what is {on}?", "what is {of} the {ref}?"),
    ("nothing is {a_on} but the {a}. nothing is {b_on} but the {b}.", "say what is {on}.", "say what is {of} the {ref}."),
]

TEMPLATES_3 = [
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
    ("the {a} is {of} the {b}", " and ", "from the {y}, which way is the {x}?"),
    ("{a} {of} {b}", " then ", "where is the {x} from the {y}?"),
    ("the {a} is {of} the {b}", ", next ", "which side of the {y} is the {x}?"),
    ("the {a} was placed {of} the {b}", ", ", "how is the {x} placed, seen from the {y}, which way?"),
]

TEMPLATES = [*TEMPLATES_2, *TEMPLATES_3]
LEVEL_2_FORMS = tuple(range(len(TEMPLATES_2)))  # 0 to 23
CHAIN_FORMS = tuple(range(len(TEMPLATES_2), len(TEMPLATES)))  # 24 to 47
N_FORMS = len(TEMPLATES)
FORM_LEVEL = {form: (2 if form in LEVEL_2_FORMS else 3) for form in range(N_FORMS)}

HELD_OUT_FORMS = {2: 6, 3: 6}  # of 24 per level; the other 18 are training forms
TRAIN_LENGTHS = (1, 2)
LONGER_LENGTHS = (3, 4)
HELD_OUT_OBJECTS = 10  # never in train: the ten new drawings
TRANSFER_OBJECTS = 4  # of the held-out objects: inside chains with train objects
UNSEEN_IN_TRAIN = 0.10  # share of the pairs and of the triples of train objects that train never puts together
MISSING_SHARE = 0.08  # share of train and dev items with a missing fact
CONTRADICTION_SHARE = 0.04  # share of train and dev items with contradictory facts
STRAIGHT_SHARE = 0.6  # share of straight chains among the answerable length 2 items
HELD_OUT_RECIPES = 0.25  # share of level 2 and of straight chain recipes kept for dev and eval_known
POOL_EVAL_SHARE = 0.5  # of each pool: the share eval_known draws from; dev draws from the rest only
PICTURE_SHARE = 0.15  # share of train and dev answerable items drawn as a picture input (input_kind 1)
PICTURE_JITTER = 0.04  # placement jitter of a training picture, in fractions of the picture, per object and axis
# A contradiction recipe is (pair, axis). The 300 of train pairs are dealt three ways: a reserved share for
# eval_missing alone (M4R: full train used to use them all up), a share for dev alone (a dev recipe may not be
# a train recipe), and the rest for train.
CONTRADICTION_RESERVE = 0.5  # share of contradiction recipes that only eval_missing may tell
DEV_SHARE_OF_REST = 1 / 3  # of the rest: dev's own share, disjoint from train's (dev recipes may not be train's)
DEV_HELD_OUT_FORM_SHARE = 0.5  # share of dev's answerable level 2 and chain items worded in the held-out forms
MISSING_OF_EVAL_MISSING = 0.6  # share of label 1 items in eval_missing; the rest are contradictions
TWO_FACT_CHAINS = 2  # the longest chain of train; the bar never uses end_facts on this length
# Picture recipes are dealt from the 2,400 level 2 recipes of train pairs (both orientations x eight asks):
# these two counts go to eval_pictures and to the pictures of dev; the rest, 1,200 or more, to the pictures of
# train. Each is a hard cap: a picture item is unique by recipe in every split and never in two splits.
PICTURE_RECIPES_EVAL = 400
PICTURE_RECIPES_DEV = 200
# Side asks from a picture ("where is a from b?", answer a side): their recipes are (pair, orientation, 8 + axis),
# 600 for the 150 train pairs, dealt the same way; train's pictures get the rest and repeat them with new jitter.
PICTURE_SIDE_RECIPES_EVAL = 200
PICTURE_SIDE_RECIPES_DEV = 100
# Answerable one-fact "where" recipes (pair, orientation, axis), 600: train and dev each tell their own share, so
# dev has them in training forms and in held-out forms at both sizes.
ONE_FACT_DEV_SHARE = 1 / 3
NEW_OBJECT_SIDE_SHARE = 1 / 3  # share of eval_new_object asking a side (answer known, one object new)
LONGER_HELD_OUT_FORM_SHARE = 0.5  # share of eval_longer_chains worded in the held-out forms (M4R, change 8)


# --- facts ---

def normal_form(facts):
    """Facts as (a, side, b) in any direction and order -> sorted, using only "left" and "top"."""
    return tuple(sorted((a, side, b) if side in ("left", "top") else (b, OPPOSITE[side], a) for a, side, b in facts))


def chain_facts(order, directions):
    """order[i] is directions[i] of order[i + 1]. Normal form."""
    return normal_form(zip(order, directions, order[1:]))


def objects_of(recipe):
    """Every object named in the facts of a recipe."""
    return frozenset(name for fact in recipe[0] for name in (fact[0], fact[2]))


def pairs_in(recipe):
    names = sorted(objects_of(recipe))
    return {frozenset(pair) for pair in itertools.combinations(names, 2)}


def ends_answer(directions):
    """The side of the first end from the last end when all steps agree, else "cannot tell"."""
    return directions[0] if len(set(directions)) == 1 else CANNOT_TELL


def _axis_orders(names, facts, axis):
    """Every strict order of `names` along `axis` (0 horizontal, 1 vertical) that fits the facts on that axis.

    The two axes are independent: a fact constrains one axis only, so a world is a pair of orders, one per axis.
    """
    side_of = ("left", "top")
    wanted = side_of[axis]
    out = []
    for order in itertools.permutations(names):
        place = {name: i for i, name in enumerate(order)}
        if all(place[a] < place[b] for a, side, b in facts if side == wanted):
            out.append(place)
    return out


def solve(recipe):
    """The answer by enumeration over orders. The script solver, and the second check that text, picture and
    answer agree. It reads the recipe, never the text.

    A world is one strict order of the named objects per axis. "Where is x from y?" collects, over every fitting
    world, the side of x seen from y; one side surviving means that side, more than one (or none) means "cannot
    tell". The axes are independent, so the surviving sides are the union over both axes.
    """
    facts, ask = recipe
    facts = normal_form(facts)  # the solver reads normal form only; a "right" or "bottom" fact is mirrored here
    asked = {ask[1], ask[2]} if ask[0] == "where" else {ask[2]} if ask[0] == "of" else set()
    named = sorted(objects_of((facts, ask)) | asked)
    if ask[0] in ("on", "of"):
        seen = set()
        if ask[0] == "on":
            axis, wanted = AXIS[ask[1]], ask[1]
            for place in _axis_orders(named, facts, axis):
                first = min(place, key=place.get) if wanted in ("left", "top") else max(place, key=place.get)
                seen.add(first)
        else:
            axis = AXIS[ask[1]]
            for place in _axis_orders(named, facts, axis):
                for name in named:
                    if name != ask[2]:
                        before = place[name] < place[ask[2]]
                        if before == (ask[1] in ("left", "top")):
                            seen.add(name)
        return seen.pop() if len(seen) == 1 else CANNOT_TELL
    x, y = ask[1], ask[2]
    seen = set()
    for axis, sides in ((0, ("left", "right")), (1, ("top", "bottom"))):
        if not any(AXIS[side] == axis for _, side, _ in facts):
            continue  # an axis nothing is told about cannot decide a side, as in the ladder's solver
        for place in _axis_orders(named, facts, axis):
            if place[x] < place[y]:
                seen.add(sides[0])
            elif place[x] > place[y]:
                seen.add(sides[1])
    return seen.pop() if len(seen) == 1 else CANNOT_TELL


# --- wording ---

def _said(fact, rng):
    a, side, b = fact
    return fact if rng.random() < 0.5 else (b, OPPOSITE[side], a)


def _fact_text(template, fact):
    a, side, b = fact
    return template.format(a=a, of=OF[side], b=b)


def _asked(tail):
    """A question ends with a question mark, whatever the template's own ending."""
    tail = tail.strip()
    return tail if tail.endswith("?") else f"{tail.rstrip('.')}?"


def question(form, recipe, rng, missing=False, contradiction=False):
    """The text of one question. `missing` and `contradiction` are accepted for the format and change nothing
    visible (M4R, change 4): a label phrase gave the label away, so the label is the solver's word alone."""
    facts, ask = recipe
    if FORM_LEVEL[form] == 2:
        scene, ask_on, ask_of = TEMPLATES_2[form]
        a, side, b = _said(facts[0], rng)
        other = OPPOSITE[side]
        text = scene.format(a=a, b=b, of_a=OF[side], of_b=OF[other], a_on=ON[side], b_on=ON[other], a_side=side, b_side=other)
        if ask[0] == "on":
            return f"{text} {_asked(ask_on.format(on=ON[ask[1]]))}"
        return f"{text} {_asked(ask_of.format(of=OF[ask[1]], ref=ask[2]))}"
    one_fact, glue, ask_where = TEMPLATES_3[form - len(TEMPLATES_2)]
    said = [_said(facts[i], rng) for i in rng.permutation(len(facts))]
    told = glue.join(_fact_text(one_fact, fact) for fact in said)
    tail = _asked(ask_where.format(x=ask[1], y=ask[2]))
    return f"{told}. {tail}"


def picture_question(recipe):
    """The words that go with a picture input: the question only, never the scene."""
    ask = recipe[1]
    if ask[0] == "where":
        return PICTURE_QUESTION[2].format(x=ask[1], y=ask[2])
    if ask[0] == "on":
        return PICTURE_QUESTION[0].format(on=ON[ask[1]])
    return PICTURE_QUESTION[1].format(of=OF[ask[1]], ref=ask[2])


# --- pictures ---

def draw_picture(picture, size):
    """A picture recipe as (size, size) uint8. An empty recipe is black."""
    pixels = np.zeros((size, size), np.uint8)
    for name, x, y, width in picture:
        pixels = np.maximum(pixels, draw_object(name, size, x, y, width))
    return pixels


def scene_picture(recipe, rng=None):
    """The scene of a length 1 recipe: both objects at their places, as (name, x, y, width) tuples.

    With `rng`, every object moves by up to `PICTURE_JITTER` on each axis from its place (M4R, change 3), so a
    training picture is not one fixed pixel pattern per recipe. The two places are half a picture apart and the
    objects are `WIDTH` wide, so the jitter never brings them to touch or to change sides.
    """
    (a, side, b), = recipe[0]
    places = {side: a, OPPOSITE[side]: b}
    out = []
    for s in (side, OPPOSITE[side]):
        x, y = PLACE[s]
        if rng is not None:
            x += (rng.random() - 0.5) * 2 * PICTURE_JITTER
            y += (rng.random() - 0.5) * 2 * PICTURE_JITTER
        out.append((places[s], x, y, WIDTH))
    return tuple(out)


# --- the world ---

class World:
    """One seed's world: the split plan, and a generator of items.

    `plan` is plain data: the held-out forms per level, the objects never trained, the pairs and the triples
    that train never puts together, all as ids. `items(split)` returns the finished items of a split as dicts
    with object names in the recipes. The plan comes from `default_rng([seed, 1])`. Every call of `items(split)`
    starts a fresh stream `default_rng([seed, 2, split])`, so it is a pure function of the seed, the size and the
    split: a change to one split never moves another, and calling twice gives the same items.
    """

    def __init__(self, seed, size="small"):
        if size not in SIZES:
            raise ValueError(f"unknown size {size!r}, expected one of {sorted(SIZES)}")
        self.seed, self.size = seed, size
        self.plan = self._plan(np.random.default_rng([seed, 1]))
        self.counts = SIZES[size]

    @staticmethod
    def _plan(rng):
        plan = {"forms": {}, "objects": {}, "pairs": {}, "triples": {}}
        for level, forms in ((2, LEVEL_2_FORMS), (3, CHAIN_FORMS)):
            chosen = sorted(rng.permutation(forms)[:HELD_OUT_FORMS[level]].tolist())
            plan["forms"][level] = {"held_out": chosen, "train": sorted(set(forms) - set(chosen))}
        # Ten objects never appear in train: the ten new drawings, so train keeps the ladder's object set.
        # Four of them are the transfer objects: inside chains with train objects (eval_transfer).
        held = list(range(OLD_COUNT, len(OBJECTS)))
        plan["objects"]["held_out"] = held
        plan["objects"]["train"] = list(range(OLD_COUNT))
        plan["objects"]["transfer"] = sorted(rng.permutation(held)[:TRANSFER_OBJECTS].tolist())
        known = plan["objects"]["train"]
        pairs = list(itertools.combinations(known, 2))
        order = rng.permutation(len(pairs))
        n = max(40, round(UNSEEN_IN_TRAIN * len(pairs)))
        plan["pairs"]["eval_new_pair"] = sorted(frozenset(pairs[i]) for i in order[:n])
        plan["pairs"]["train"] = sorted(frozenset(pairs[i]) for i in order[n:])
        # No chain of train, or of any eval split other than eval_new_pair, tells a held-out pair.
        triples = [c for c in itertools.combinations(known, 3)
                   if not any(frozenset(p) in plan["pairs"]["eval_new_pair"] for p in itertools.combinations(c, 2))]
        order = rng.permutation(len(triples))
        n = max(40, round(UNSEEN_IN_TRAIN * len(triples)))
        plan["triples"]["eval_new_triple"] = sorted(frozenset(triples[i]) for i in order[:n])
        plan["triples"]["train"] = sorted(frozenset(triples[i]) for i in order[n:])
        # Recipes held out for dev and eval_known, so that a large train cannot use them all. A level 2 recipe
        # is (pair, orientation, ask) with the eight asks of World._level_2_recipes per orientation; a chain
        # recipe is a chain of two facts over a train triple: (triple, order, directions). `directions` indexes
        # the six patterns of DIRECTIONS_2: two straight and four turning, so the pool keeps the turning share.
        # Each pool is split in two (M4R, change 7): eval_known draws from one half, dev from the other, so
        # tuning on dev never sees an eval_known recipe.
        plan["recipes"] = {}
        l2 = [(tuple(sorted(p)), o, a) for p in plan["pairs"]["train"] for o in (0, 1) for a in range(8)]
        order = rng.permutation(len(l2))
        n = round(HELD_OUT_RECIPES * len(l2))
        pool = [l2[i] for i in order[:n]]
        cut = round(POOL_EVAL_SHARE * len(pool))
        plan["recipes"]["level_2_eval"] = sorted(pool[:cut])
        plan["recipes"]["level_2_dev"] = sorted(pool[cut:])
        chain = [(tuple(sorted(t)), o, d) for t in plan["triples"]["train"] for o in range(6) for d in range(len(World.DIRECTIONS_2))]
        order = rng.permutation(len(chain))
        n = round(HELD_OUT_RECIPES * len(chain))
        pool = [chain[i] for i in order[:n]]
        cut = round(POOL_EVAL_SHARE * len(pool))
        plan["recipes"]["chain_eval"] = sorted(pool[:cut])
        plan["recipes"]["chain_dev"] = sorted(pool[cut:])
        # Contradiction recipes, (pair as a sorted tuple, axis), dealt three ways (M4R, change 6): eval_missing
        # gets a reserved share that train and dev never tell, so the full build keeps them for the split that
        # tests them; dev gets its own share, because a dev recipe may not be a train recipe; train gets the rest.
        # 150 train pairs x 2 axes = 300; each recipe has two ask orders that fold to one key.
        contradictions = [(tuple(sorted(p)), ax) for p in plan["pairs"]["train"] for ax in (0, 1)]
        order = rng.permutation(len(contradictions))
        n_eval = round(CONTRADICTION_RESERVE * len(contradictions))
        n_dev = round(DEV_SHARE_OF_REST * (len(contradictions) - n_eval))
        plan["contradictions"] = {
            "eval_missing": sorted(contradictions[i] for i in order[:n_eval]),
            "dev": sorted(contradictions[i] for i in order[n_eval:n_eval + n_dev]),
            "train": sorted(contradictions[i] for i in order[n_eval + n_dev:]),
        }
        # Picture recipes (M4R, change 3): the level 2 recipes of train pairs, 150 x 16 = 2,400 object asks and
        # 150 x 4 = 600 side asks, are each dealt three ways, so no picture is ever in two splits: eval_pictures,
        # the pictures of dev, the pictures of train. A picture item of dev and eval_pictures is unique by recipe, so
        # their parts are hard caps on their picture counts. Text items may use any recipe; only pictures are dealt.
        plan["pictures"] = {"eval_pictures": [], "dev": [], "train": []}
        for asks, n_eval, n_dev in ((range(8), PICTURE_RECIPES_EVAL, PICTURE_RECIPES_DEV),
                                    (range(8, 10), PICTURE_SIDE_RECIPES_EVAL, PICTURE_SIDE_RECIPES_DEV)):
            ids = [(tuple(sorted(p)), o, a) for p in plan["pairs"]["train"] for o in (0, 1) for a in asks]
            order = rng.permutation(len(ids))
            for split, part in (("eval_pictures", order[:n_eval]), ("dev", order[n_eval:n_eval + n_dev]),
                                ("train", order[n_eval + n_dev:])):
                plan["pictures"][split] += [ids[i] for i in part]
        plan["pictures"] = {split: sorted(ids) for split, ids in plan["pictures"].items()}
        ids = [(tuple(sorted(p)), o, axis) for p in plan["pairs"]["train"] for o in (0, 1) for axis in (0, 1)]
        order = rng.permutation(len(ids))
        n = round(ONE_FACT_DEV_SHARE * len(ids))
        plan["one_fact"] = {"dev": sorted(ids[i] for i in order[:n]), "train": sorted(ids[i] for i in order[n:])}
        return plan

    # -- held-out recipes, as the generator and the checker both see them --
    # `order` is the index of a permutation of the positions of the sorted triple, as itertools.permutations
    # enumerates them: (0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0).
    PERMUTATIONS = tuple(itertools.permutations(range(3)))
    ORDER_INDEX = {p: i for i, p in enumerate(PERMUTATIONS)}
    # The six direction patterns of a two-step chain: two straight, four turning (the answer is "cannot tell").
    DIRECTIONS_2 = (("left", "left"), ("top", "top"), ("left", "right"), ("right", "left"), ("top", "bottom"), ("bottom", "top"))
    DIRECTION_INDEX = {d: i for i, d in enumerate(DIRECTIONS_2)}

    @classmethod
    def chain_id(cls, names, directions):
        """(triple, order, directions) of a chain built from `names` in that order with those step directions.

        `names[i]` is `directions[i]` of `names[i + 1]`. The order is the permutation of the sorted triple's
        positions; the directions index DIRECTIONS_2. The recipe alone cannot give this for a turning chain
        (its two facts are "A left of B, C left of B"), so the builder records it when it builds the chain.
        """
        first, middle, last = names
        triple = tuple(sorted(OBJECTS.index(n) for n in names))
        positions = {o: i for i, o in enumerate(triple)}
        order = cls.ORDER_INDEX[tuple(positions[OBJECTS.index(n)] for n in (first, middle, last))]
        return (triple, order, cls.DIRECTION_INDEX[tuple(directions)])

    @classmethod
    def level_2_recipe_id(cls, recipe):
        """(pair, orientation, ask) of a level 2 recipe, or None. `ask` is 0 to 7 within the orientation."""
        facts, ask = recipe
        if len(facts) != 1 or ask[0] not in ("on", "of"):
            return None
        pair = tuple(sorted(OBJECTS.index(n) for n in objects_of(recipe)))
        orientation = cls.orientation_of(recipe)
        for a, r in enumerate(cls._level_2_recipes(tuple(OBJECTS[i] for i in pair))[orientation * 8:]):
            if r[1] == ask:
                return (pair, orientation, a)
        return None

    # -- which objects may meet in a split --

    def _pick_set(self, rng, split, size):
        """A tuple of `size` object names allowed to meet in the split, sorted."""
        objects, pairs, triples = self.plan["objects"], self.plan["pairs"], self.plan["triples"]
        held_pairs = set(pairs["eval_new_pair"])
        names = lambda ids: [OBJECTS[int(i)] for i in ids]
        if split == "eval_new_pair":
            pool = pairs["eval_new_pair"]
            return tuple(sorted(names(pool[rng.integers(len(pool))])))
        if split == "eval_new_triple":
            pool = triples["eval_new_triple"]
            return tuple(sorted(names(pool[rng.integers(len(pool))])))
        if split == "eval_new_object":
            new, known = objects["held_out"], objects["train"]
            return tuple(sorted(names((new[rng.integers(len(new))], known[rng.integers(len(known))]))))
        if split == "eval_transfer":
            transfer, known = objects["transfer"], objects["train"]
            n_new = min(1 + int(rng.integers(2)), size - 1)
            new = names(rng.choice(transfer, n_new, replace=False))
            rest = names(rng.choice(known, size - n_new, replace=False))
            return tuple(sorted(new + rest))
        if size == 2:
            pool = pairs["train"]
            return tuple(sorted(names(pool[rng.integers(len(pool))])))
        if size == 3:
            pool = triples["train"]
            return tuple(sorted(names(pool[rng.integers(len(pool))])))
        for _ in range(10000):  # sizes 4 and 5: train objects, and no held-out pair is told
            ids = rng.choice(objects["train"], size, replace=False).tolist()
            if not any(frozenset(p) in held_pairs for p in itertools.combinations(ids, 2)):
                return tuple(sorted(names(ids)))
        raise RuntimeError("no set of train objects without a held-out pair")

    # -- recipes --

    @staticmethod
    def _level_2_recipes(pair):
        """All level 2 questions about a pair: both orientations, both axes, both sides, "on" and "of".

        Sixteen recipes. The first eight put the name-sorted first object on the left or top (orientation 0),
        the other eight put it on the right or bottom (orientation 1). M4R found that with one orientation a
        reader of the asked side and the names' alphabetical order, ignoring the facts, scored 100 %; J08 drew
        both orders (`cards/ladder.py`, `_level_2`). The orientation is part of the recipe id, so the pools
        and the checker see it.
        """
        first, second = sorted(pair)
        out = []
        for flipped in (False, True):  # orientation 0: first on left/top; 1: first on right/bottom
            a, b = (second, first) if flipped else (first, second)
            for side in ("left", "top"):
                facts = normal_form([(a, side, b)])
                places = {side: a, OPPOSITE[side]: b}
                for s in (side, OPPOSITE[side]):
                    out.append((facts, ("on", s)))
                    out.append((facts, ("of", s, places[OPPOSITE[s]])))
        return out

    N_LEVEL_2_ASKS = 16  # recipes per pair: two orientations x eight asks

    @staticmethod
    def orientation_of(recipe):
        """0 if the name-sorted first object of a length 1 recipe is on the left or top, 1 otherwise."""
        (a, side, b), = recipe[0]
        return 0 if sorted((a, b))[0] == a else 1

    @staticmethod
    def _directions(rng, length, straight):
        """The direction of every step: one axis and one way for a straight chain, mixed for a turning one."""
        if straight:
            return ("left" if rng.random() < 0.5 else "top",) * length
        choices = ("left", "right") if rng.random() < 0.5 else ("top", "bottom")
        while True:
            d = tuple(rng.choice(choices) for _ in range(length))
            if len(set(d)) > 1:
                return d

    # -- items --

    @staticmethod
    def recipe_key(recipe):
        """What must not repeat between train and an eval split: the facts and the ask, "A from C" being "C from A"."""
        facts, ask = recipe
        if ask[0] == "where":
            ask = ("where", *sorted(ask[1:]))
        return normal_form(facts), ask

    def _item(self, split, rng, recipe, form, label=ANSWERABLE, picture=None, text=None, input_kind=0, **unused):
        if text is None:
            text = question(form, recipe, rng)
        return {
            "split": split, "recipe": recipe, "answer": solve(recipe), "question": text, "form": int(form),
            "length": len(recipe[0]), "level": LEVEL_OF_LENGTH[min(len(recipe[0]), 4)], "label_kind": label,
            "objects": sorted(objects_of(recipe)), "picture": picture, "input_kind": int(input_kind),
        }

    def _one_fact_where(self, split, rng, rid, forms):
        """One fact said in a chain form, asked "where is a from b?": answerable, the answer is a side (M4R,
        change 4). `rid` is (pair, orientation, axis) from the split's own share of `plan["one_fact"]`."""
        facts, ask = self._side_recipe(rng, rid[0], rid[1], rid[2])
        return self._item(split, rng, (facts, ask), rng.choice(forms))

    def _side_recipe(self, rng, pair, orientation, axis):
        first, second = sorted(OBJECTS[i] for i in pair)
        a, b = (first, second) if orientation == 0 else (second, first)
        x, y = (a, b) if rng.random() < 0.5 else (b, a)
        return normal_form([(a, ("left", "top")[axis], b)]), ("where", x, y)

    def _level_2_item(self, split, rng, pair, forms, picture_input=False):
        recipe = self._level_2_recipes(pair)[rng.integers(self.N_LEVEL_2_ASKS)]
        form = int(rng.choice(forms))
        if picture_input:
            return self._picture_item(split, rng, recipe, form)
        return self._item(split, rng, recipe, form)

    def _picture_item(self, split, rng, recipe, form):
        """A level 2 recipe as a picture input: the scene drawn with jitter, the bare ask in words."""
        picture = scene_picture(recipe, rng)
        return self._item(split, rng, recipe, form, picture=picture, text=picture_question(recipe), input_kind=1)

    def _from_picture_id(self, split, rng, rid):
        """A picture item from a dealt picture recipe id (pair, orientation, ask), in a training form. Asks 0 to 7
        are the object asks of `_level_2_recipes`; 8 and 9 the side ask on axis 0 and 1."""
        pair, orientation, ask = rid
        if ask >= 8:
            recipe = self._side_recipe(rng, pair, orientation, ask - 8)
        else:
            recipe = self._level_2_recipes(tuple(OBJECTS[i] for i in pair))[orientation * 8 + ask]
        return self._picture_item(split, rng, recipe, int(rng.choice(self.plan["forms"][2]["train"])))

    def _chain_item(self, split, rng, names, length, forms, label=ANSWERABLE, contradiction_ids=None):
        names = [names[i] for i in rng.permutation(len(names))]
        if label == ANSWERABLE:
            directions = self._directions(rng, length, rng.random() < STRAIGHT_SHARE)
            facts = chain_facts(names, directions)
            ends = [names[0], names[-1]] if rng.random() < 0.5 else [names[-1], names[0]]
            item = self._item(split, rng, (facts, ("where", ends[0], ends[1])), rng.choice(forms))
            if length == 2:
                item["chain_id"] = self.chain_id(names, directions)
            return item
        if label == MISSING:
            # A straight chain of `length` facts with one left out. The question names the two ends of the whole
            # chain, so the object that lost its fact has no place and nothing follows. Nothing in the text says
            # so (M4R, change 4): the solver says "cannot tell", and the label is its word.
            facts = chain_facts(names, self._directions(rng, length, True))
            keep = int(rng.integers(len(facts)))
            told = tuple(f for i, f in enumerate(facts) if i != keep)
            ends = [names[0], names[-1]] if rng.random() < 0.5 else [names[-1], names[0]]
            return self._item(split, rng, (told, ("where", ends[0], ends[1])), rng.choice(forms), label=MISSING)
        # Contradiction: the same two objects, both ways round on one axis. `contradiction_ids` is a callable
        # that gives one (pair, axis) this split may tell: train samples with replacement, dev and eval_missing
        # draw without; without it, any two of `names` and either axis (never used by the plan's splits).
        if contradiction_ids is not None:
            drawn = contradiction_ids()
            if drawn is None:
                return None  # the dealt contradictions are used up; the caller falls back to another kind
            pair, axis = drawn
            a, b = (OBJECTS[i] for i in pair)
            if rng.random() < 0.5:
                a, b = b, a
        else:
            a, b = names[0], names[1]
            axis = 0 if rng.random() < 0.5 else 1
        side = ("left", "top")[axis]
        facts = normal_form([(a, side, b), (a, OPPOSITE[side], b)])
        ends = [a, b] if rng.random() < 0.5 else [b, a]
        item = self._item(split, rng, (facts, ("where", ends[0], ends[1])), rng.choice(forms), label=CONTRADICTION)
        item["contradiction_id"] = (tuple(sorted(OBJECTS.index(n) for n in (a, b))), axis)
        return item

    # -- held-out recipe pools: dev and eval_known draw from them, train never touches them --

    def _pools(self):
        """The held-out pool ids as sets (level 2 and chain, eval and dev), and the text keys train is rejected on."""
        if not hasattr(self, "_pools_cache"):
            recipes = self.plan["recipes"]
            l2_eval = {(tuple(p), o, a) for p, o, a in recipes["level_2_eval"]}
            l2_dev = {(tuple(p), o, a) for p, o, a in recipes["level_2_dev"]}
            chain_eval = {(tuple(t), o, d) for t, o, d in recipes["chain_eval"]}
            chain_dev = {(tuple(t), o, d) for t, o, d in recipes["chain_dev"]}
            # The same recipe as the text shows it: two pool ids that give one set of facts (a turning chain
            # read from either end) are one key, and train is rejected on that key. `eval_keys` is the eval half
            # alone: dev's held-out-form items are rejected on it, so dev never sees an eval_known recipe.
            rng = np.random.default_rng([self.seed, 3])
            keys = {self.recipe_key(self._from_level_2_id("train", rng, rid, LEVEL_2_FORMS[:1])["recipe"])
                    for rid in l2_eval | l2_dev}
            keys |= {self.recipe_key(self._from_chain_id("train", rng, rid, CHAIN_FORMS[:1])["recipe"])
                     for rid in chain_eval | chain_dev}
            eval_keys = {self.recipe_key(self._from_level_2_id("train", rng, rid, LEVEL_2_FORMS[:1])["recipe"])
                         for rid in l2_eval}
            eval_keys |= {self.recipe_key(self._from_chain_id("train", rng, rid, CHAIN_FORMS[:1])["recipe"])
                          for rid in chain_eval}
            self._pools_cache = {"level_2_eval": l2_eval, "level_2_dev": l2_dev, "chain_eval": chain_eval,
                                 "chain_dev": chain_dev, "keys": keys, "eval_keys": eval_keys}
        return self._pools_cache

    def _from_level_2_id(self, split, rng, rid, forms):
        pair, orientation, ask = rid
        recipe = self._level_2_recipes(tuple(OBJECTS[i] for i in pair))[orientation * 8 + ask]
        return self._item(split, rng, recipe, rng.choice(forms))

    def _from_chain_id(self, split, rng, rid, forms):
        triple, order, d = rid
        names = [OBJECTS[i] for i in triple]
        first, middle, last = (names[p] for p in self.PERMUTATIONS[order])
        directions = self.DIRECTIONS_2[d]
        facts = chain_facts([first, middle, last], directions)
        ends = [first, last] if rng.random() < 0.5 else [last, first]
        item = self._item(split, rng, (facts, ("where", ends[0], ends[1])), rng.choice(forms))
        item["chain_id"] = rid
        return item

    def train_keys(self):
        """The recipe keys of train, for the splits that must not repeat a training recipe. Built once per world."""
        if not hasattr(self, "_train_keys"):
            self._train_keys = {self.recipe_key(item["recipe"]) for item in self.items("train")}
        return self._train_keys

    def items(self, split):
        """All items of a split, as dicts: a pure function of the seed, the size and the split.

        Within a split no question text repeats (pictures: no recipe
        repeats, except in train, where each repeat has its own jitter). Train never tells a held-out recipe
        of the pools and never a reserved contradiction; dev and eval_known draw their answerable items from
        their own half of the pools, so they are disjoint from train and from each other by construction. Every
        other eval split rejects any recipe train has. Train itself may repeat a recipe in another wording: that
        is recombination, the point of the corpus.

        Picture inputs (input_kind 1) are in eval_pictures, and in a fixed share of the answerable items of
        train and dev, whose recipes are drawn apart from eval_pictures' (M4R, change 3): a training picture is
        never the picture of an eval_pictures item.
        """
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}")
        rng = np.random.default_rng([self.seed, 2, SPLITS.index(split)])
        f2, f3 = self.plan["forms"][2]["train"], self.plan["forms"][3]["train"]
        h2, h3 = self.plan["forms"][2]["held_out"], self.plan["forms"][3]["held_out"]
        pools = self._pools()
        pool_keys, eval_pool_keys = pools["keys"], pools["eval_keys"]
        l2_dev, chain_dev = sorted(pools["level_2_dev"]), sorted(pools["chain_dev"])
        l2_eval, chain_eval = sorted(pools["level_2_eval"]), sorted(pools["chain_eval"])
        set_of = lambda size: self._pick_set(rng, split, size)
        forbidden = set() if split in ("train", "eval_new_wording", "eval_pictures") else self.train_keys()
        # The dealt picture recipes of this split, shuffled once and drawn without replacement (none for a split
        # without picture items).
        dealt = list(self.plan["pictures"].get(split, ()))
        dealt = [dealt[i] for i in rng.permutation(len(dealt))]
        contradictions = self.plan["contradictions"].get(split, [])
        # dev's and eval_missing's items are unique by recipe, so their contradictions are drawn without
        # replacement; train repeats recipes in other wordings and samples with replacement.
        if split == "train":
            draw_contradiction = lambda: contradictions[rng.integers(len(contradictions))]
        else:
            shuffled = [contradictions[i] for i in rng.permutation(len(contradictions))]
            draw_contradiction = lambda: shuffled.pop() if shuffled else None
        # The shares of train and dev: missing and contradiction items first, then the picture share of what is
        # left, then the answerable text items. `answerable` is the share that is neither missing nor contradictory.
        one_fact = self.plan["one_fact"].get(split, [])
        # eval_missing's label counts are exact: every reserved contradiction up to the planned share
        n = self.counts[split]
        n_contradictions = min(round((1 - MISSING_OF_EVAL_MISSING) * n), len(contradictions))
        contradictions_out = 0

        def level_2(forms_2, forms_3):
            """A level 2 text item of train or dev: a share asks "where" from the split's own one-fact recipes."""
            if rng.random() < ONE_FACT_WHERE_SHARE:
                return self._one_fact_where(split, rng, one_fact[rng.integers(len(one_fact))], forms_3)
            return self._level_2_item(split, rng, set_of(2), forms_2)

        answerable = 1 - MISSING_SHARE - CONTRADICTION_SHARE
        picture_cut = MISSING_SHARE + CONTRADICTION_SHARE + PICTURE_SHARE * answerable
        out, seen, seen_recipes = [], set(), set()
        tries = 0
        while len(out) < self.counts[split]:
            tries += 1
            if tries > 2000 * self.counts[split]:
                raise RuntimeError(f"{split}: only {len(out)} of {self.counts[split]} items with a recipe train "
                                   f"does not have; the world is too small for this size")
            r = rng.random()
            if split in ("train", "dev"):
                # dev words half of its items in the held-out forms, missing and contradictory ones too, so that
                # neither the form nor the fact count says which label an item has
                held = split == "dev" and rng.random() < DEV_HELD_OUT_FORM_SHARE
                forms_2, forms_3 = (h2, h3) if held else (f2, f3)
                if r < MISSING_SHARE:
                    item = self._chain_item(split, rng, set_of(3), 2, forms_3, label=MISSING)
                elif r < MISSING_SHARE + CONTRADICTION_SHARE:
                    item = self._chain_item(split, rng, (), 2, forms_3, label=CONTRADICTION, contradiction_ids=draw_contradiction)
                    if item is None:
                        continue  # dev's dealt contradictions are used up; the share goes to the other kinds
                elif r < picture_cut and dealt:
                    # the picture path is trained: a dealt level 2 recipe drawn as a picture, with jitter. Train draws
                    # with replacement (a new jitter each time), so its picture share holds at full size.
                    item = self._from_picture_id(split, rng, dealt[rng.integers(len(dealt))] if split == "train" else dealt.pop())
                elif r < picture_cut:
                    item = level_2(forms_2, forms_3)  # dealt pictures used up: a text item
                elif split == "dev" and held:
                    # the G6 cell of dev: two-fact chains and level 2 said in a new way, on train pairs and triples
                    item = (level_2(h2, h3) if rng.random() < 0.5 else self._chain_item(split, rng, set_of(3), 2, h3))
                elif split == "dev":
                    if rng.random() >= 0.5:
                        item = self._from_chain_id(split, rng, chain_dev[rng.integers(len(chain_dev))], f3)
                    elif rng.random() < ONE_FACT_WHERE_SHARE:
                        item = self._one_fact_where(split, rng, one_fact[rng.integers(len(one_fact))], f3)
                    else:
                        item = self._from_level_2_id(split, rng, l2_dev[rng.integers(len(l2_dev))], f2)
                elif rng.random() < 0.5:
                    item = level_2(f2, f3)
                else:
                    item = self._chain_item(split, rng, set_of(3), 2, f3)
            elif split == "eval_known":
                # New sets of known objects in known forms: answerable level 2 and chain items from the eval pools.
                if rng.random() < 0.25:
                    item = self._from_level_2_id(split, rng, l2_eval[rng.integers(len(l2_eval))], f2)
                else:
                    item = self._from_chain_id(split, rng, chain_eval[rng.integers(len(chain_eval))], f3)
            elif split == "eval_new_wording":
                if rng.random() < 0.5:
                    item = self._level_2_item(split, rng, set_of(2), h2)
                else:
                    item = self._chain_item(split, rng, set_of(3), 2, h3)
            elif split == "eval_new_pair":
                item = self._level_2_item(split, rng, set_of(2), f2)
            elif split == "eval_new_object":
                # object asks, and a share of side asks: "name the familiar object" answers every object ask that
                # can be scored, so the winnable transfer cell is the side of a new object against a known one
                if rng.random() < NEW_OBJECT_SIDE_SHARE:
                    pair = tuple(OBJECTS.index(name) for name in set_of(2))
                    recipe = self._side_recipe(rng, pair, int(rng.integers(2)), int(rng.integers(2)))
                    item = self._item(split, rng, recipe, rng.choice(f3))
                else:
                    item = self._level_2_item(split, rng, set_of(2), f2)
            elif split == "eval_new_triple":
                item = self._chain_item(split, rng, set_of(3), 2, f3)
            elif split == "eval_longer_chains":
                length = int(rng.choice(LONGER_LENGTHS))
                forms = h3 if rng.random() < LONGER_HELD_OUT_FORM_SHARE else f3  # the G6 sub-cell
                item = self._chain_item(split, rng, set_of(length + 1), length, forms)
            elif split == "eval_transfer":
                item = self._chain_item(split, rng, set_of(3), 2, f3)
            elif split == "eval_missing":
                # label 1 from train triples, recipes disjoint from train; label 2 only from the reserved
                # contradictions, which train and dev never tell. Both are unique by recipe, and the counts are
                # exact: 150 label 2 (all the reserved recipes) and 250 label 1 of 400, interleaved.
                if (len(out) + 1) * n_contradictions // n > contradictions_out:
                    item = self._chain_item(split, rng, (), 2, f3, label=CONTRADICTION, contradiction_ids=draw_contradiction)
                else:
                    item = self._chain_item(split, rng, set_of(3), 2, f3, label=MISSING)
            elif split == "eval_pictures":
                if not dealt:
                    raise RuntimeError("eval_pictures: the dealt picture recipes are used up")
                item = self._from_picture_id(split, rng, dealt.pop())
            else:
                raise AssertionError(split)
            key = self.recipe_key(item["recipe"])
            # Train must not tell a held-out pool recipe (level 2 or chain), as the text shows it. Dev and
            # eval_known draw their answerable items from the pools, so they are disjoint from train by construction.
            if split == "train" and key in pool_keys:
                continue
            # Dev's held-out-form items (the G6 cell) use train pairs and triples: they must stay off the eval half
            # of the pools, so tuning on dev never sees an eval_known recipe either.
            if split == "dev" and key in eval_pool_keys:
                continue
            repeated = (key in seen_recipes) if item["input_kind"] == 1 else (item["question"] in seen)
            # train may repeat a recipe in another wording (that is recombination) or with another jitter
            if item["input_kind"] == 1 and split == "train":
                repeated = False
            # A picture item's input is the picture and its text is the bare ask, so a recipe train told as text
            # does not give its answer away (the rule eval_pictures was always under); dev's pictures are under
            # it too, and their recipes are dealt apart from every other picture.
            in_train = key in forbidden and item["input_kind"] == 0
            if in_train or repeated or (split != "train" and key in seen_recipes):
                continue
            seen.add(item["question"])
            seen_recipes.add(key)
            contradictions_out += item["label_kind"] == CONTRADICTION
            out.append(item)
        return out


SIZES = {
    "small": dict(train=4000, dev=600, eval_known=600, eval_new_wording=600, eval_new_pair=300, eval_new_object=400,
                  eval_new_triple=400, eval_longer_chains=400, eval_transfer=400, eval_missing=400, eval_pictures=400),
    # Capped by the recipe spaces of the plan, recomputed from the code (notes/results/world-plan.md):
    # 40 held pairs make 640 level 2 asks (both orientations); 56 held triples make about 1,000 chain recipes
    # (both ask orders folded); 10 new objects with 20 old make 3,200 asks; the eval half of the pools holds
    # 300 level 2 and about 2,300 chain ids (about 1,200 distinct recipes); eval_pictures holds its 600 dealt
    # picture recipes (400 object asks, 200 side asks); eval_missing holds 150 reserved contradictions and 250
    # missing-fact items, 400 in all.
    "full": dict(train=40000, dev=2000, eval_known=900, eval_new_wording=3000, eval_new_pair=300, eval_new_object=1500,
                 eval_new_triple=1000, eval_longer_chains=2000, eval_transfer=2000, eval_missing=400, eval_pictures=600),
}
