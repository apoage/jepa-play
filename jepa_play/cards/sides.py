"""Cards for ideas/07: one object on one side of the picture, with captions and labels.

"left" means left and vertically near the middle, "top" the reverse. There are no corners.
Objects are placed by the middle of their outline, not by their centre of mass, so a top-heavy
umbrella on the left has its mass a little above the middle.
"""
import numpy as np

from jepa_play.cards.shapes import OBJECTS, draw_object

SIDES = ["left", "right", "top", "bottom"]  # a side id is a position in this list
WORDINGS = ["{object} {side}", "{article} {object} on the {side}", "{side} {object}"]
STARTS_WITH_VOWEL_SOUND = {"umbrella", "hourglass", "anchor"}

# All in fractions of the picture. Even at the extremes the object keeps a margin of
# 0.04 to the border and does not cross the middle line.
WIDTH = (0.34, 0.40)
DISTANCE_FROM_MIDDLE = (0.21, 0.26)
SIDEWAYS_SHIFT = 0.04


def captions_for(name, side):
    article = "an" if name in STARTS_WITH_VOWEL_SOUND else "a"
    return [w.format(article=article, object=name, side=side) for w in WORDINGS]


def make_cards(seed, sizes=(32, 256), jitter=4):
    """All cards as a dict of plain arrays and lists.

    A recipe is one object on one side. Recipe ids run over sides fastest: id = 4 * object + side.
    captions[recipe][wording] is a string. pictures[size][i] is a uint8 picture; picture i has
    recipe picture_recipe[i], object picture_object[i] and side picture_side[i], at every size.
    The seed only moves the pictures; recipes and captions are always the same.
    """
    if jitter < 1:
        raise ValueError(f"jitter must be at least 1, got {jitter}")
    recipe_object = np.repeat(np.arange(len(OBJECTS)), len(SIDES))
    recipe_side = np.tile(np.arange(len(SIDES)), len(OBJECTS))
    picture_recipe = np.repeat(np.arange(len(recipe_object)), jitter)

    # Draw all random numbers before looking at the sizes, so every size shows the same scene.
    rng = np.random.default_rng(seed)
    count = len(picture_recipe)
    width = rng.uniform(*WIDTH, count)
    distance = rng.uniform(*DISTANCE_FROM_MIDDLE, count)
    shift = rng.uniform(-SIDEWAYS_SHIFT, SIDEWAYS_SHIFT, count)

    pictures = {size: np.zeros((count, size, size), np.uint8) for size in sizes}
    for i, recipe in enumerate(picture_recipe):
        name, side = OBJECTS[recipe_object[recipe]], SIDES[recipe_side[recipe]]
        x, y = {
            "left": (0.5 - distance[i], 0.5 + shift[i]),
            "right": (0.5 + distance[i], 0.5 + shift[i]),
            "top": (0.5 + shift[i], 0.5 - distance[i]),
            "bottom": (0.5 + shift[i], 0.5 + distance[i]),
        }[side]
        for size in sizes:
            pictures[size][i] = draw_object(name, size, x, y, width[i])

    return {
        "seed": seed,
        "objects": list(OBJECTS),
        "sides": list(SIDES),
        "recipe_object": recipe_object,
        "recipe_side": recipe_side,
        "captions": [captions_for(OBJECTS[o], SIDES[s]) for o, s in zip(recipe_object, recipe_side)],
        "pictures": pictures,
        "picture_recipe": picture_recipe,
        "picture_object": recipe_object[picture_recipe],
        "picture_side": recipe_side[picture_recipe],
    }


def object_folds(seed, k=5):
    """k pairs (train object ids, test object ids). Every object is tested exactly once.

    Select cards with np.isin(cards["picture_object"], ids). Whole objects move together,
    so every fold has all four sides equally often.
    """
    if not 2 <= k <= len(OBJECTS):
        raise ValueError(f"k must be between 2 and {len(OBJECTS)}, got {k}")
    order = np.random.default_rng(seed).permutation(len(OBJECTS))
    return [(np.setdiff1d(order, test), np.sort(test)) for test in np.array_split(order, k)]


def caption_folds():
    """Pairs (train wording ids, test wording ids), holding out one wording at a time.

    Careful: "star left" and "left star" hold the same words. A model that ignores word order
    passes those two folds for free; only holding out "a star on the left" brings new words.
    """
    ids = np.arange(len(WORDINGS))
    return [(ids[ids != held_out], ids[ids == held_out]) for held_out in ids]
