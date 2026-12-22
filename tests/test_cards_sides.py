"""The cards of ideas/07: words, pictures and labels must agree, and the folds must not leak."""
import itertools

import numpy as np
import pytest

from jepa_play.cards.shapes import OBJECTS, draw_object
from jepa_play.cards.sides import SIDES, caption_folds, make_cards, object_folds

SEEDS = (0, 1, 2)
DIRECTION_WORDS = (
    "left right top bottom up down upper lower above below over under high low north south east west "
    "middle center centre corner side front back near far arrow"
).split()


@pytest.fixture(scope="module", params=SEEDS)
def cards(request):
    return make_cards(request.param)


def side_seen(picture):
    """The side the white mass lies on, or None if it is near the middle or in a corner."""
    grid = (np.arange(len(picture)) + 0.5) / len(picture) - 0.5
    mass = picture.astype(float)
    x = (mass.sum(0) * grid).sum() / mass.sum()
    y = (mass.sum(1) * grid).sum() / mass.sum()
    # Top-heavy objects (umbrella, hammer) have their mass up to 0.11 above their middle,
    # so ask for a clear winner between the two directions, not for exactly zero sideways.
    if max(abs(x), abs(y)) < 0.1 or max(abs(x), abs(y)) < 1.5 * min(abs(x), abs(y)):
        return None
    if abs(x) > abs(y):
        return "left" if x < 0 else "right"
    return "top" if y < 0 else "bottom"


def difference(a, b):
    """0 for equal pictures, 1 for pictures that share no white."""
    a, b = a.astype(float), b.astype(float)
    return np.abs(a - b).sum() / np.maximum(a, b).sum()


def test_object_names():
    assert len(OBJECTS) == len(set(OBJECTS)) == 20
    for name in OBJECTS:
        assert name.isalpha() and name.islower()
        assert not [word for word in DIRECTION_WORDS if word in name], name


def test_objects_are_centred_and_mirror_symmetric():
    # Otherwise the drawing itself could hint at a side.
    for name in OBJECTS:
        picture = draw_object(name, 256)
        assert difference(picture, picture[:, ::-1]) < 0.03, name
        for axis in (0, 1):
            used = np.flatnonzero(picture.max(axis))
            assert abs(used[0] + used[-1] - 255) < 0.08 * 256, name


def test_objects_differ_at_32():
    # At the width used on the cards, not only when an object fills the picture.
    pictures = {name: draw_object(name, 32, width=0.37) for name in OBJECTS}
    pairs = [(difference(pictures[a], pictures[b]), a, b) for a, b in itertools.combinations(OBJECTS, 2)]
    print("closest pairs:", [(round(float(d), 3), a, b) for d, a, b in sorted(pairs)[:3]])
    assert min(pairs)[0] > 0.2


def test_shapes_of_the_result(cards):
    assert len(cards["recipe_object"]) == len(cards["recipe_side"]) == len(cards["captions"]) == 80
    assert len(set(zip(cards["recipe_object"].tolist(), cards["recipe_side"].tolist()))) == 80
    assert np.bincount(cards["picture_recipe"]).tolist() == [4] * 80
    for size in (32, 256):
        assert cards["pictures"][size].shape == (320, size, size)
        assert cards["pictures"][size].dtype == np.uint8


def test_captions_match_labels(cards):
    for o, s, captions in zip(cards["recipe_object"], cards["recipe_side"], cards["captions"]):
        name, side = OBJECTS[o], SIDES[s]
        article = "an" if name in ("umbrella", "hourglass", "anchor") else "a"
        assert captions == [f"{name} {side}", f"{article} {name} on the {side}", f"{side} {name}"]


def test_same_seed_same_bytes():
    a, b, other = make_cards(5), make_cards(5), make_cards(6)
    for size in (32, 256):
        assert a["pictures"][size].tobytes() == b["pictures"][size].tobytes()
        assert a["pictures"][size].tobytes() != other["pictures"][size].tobytes()
    assert a["captions"] == b["captions"] == other["captions"]


def test_jitter_gives_different_pictures(cards):
    for size in (32, 256):
        assert len({picture.tobytes() for picture in cards["pictures"][size]}) == 320


def test_mass_lies_on_the_labelled_side(cards):
    for size in (32, 256):
        seen = [side_seen(picture) for picture in cards["pictures"][size]]
        assert seen == [SIDES[s] for s in cards["picture_side"]]


def test_side_check_can_fail():
    assert side_seen(draw_object("ball", 32, 0.5, 0.5, 0.37)) is None  # middle
    assert side_seen(draw_object("ball", 32, 0.25, 0.25, 0.37)) is None  # corner
    assert side_seen(draw_object("ball", 32, 0.75, 0.5, 0.37)) == "right"


def test_nothing_blank_or_cut_off(cards):
    for size in (32, 256):
        pictures = cards["pictures"][size]
        assert (pictures.max(axis=(1, 2)) > 200).all()  # thin ladder bars are not pure white at 32
        assert (pictures.mean(axis=(1, 2)) / 255 > 0.03).all()
        for border in (pictures[:, 0], pictures[:, -1], pictures[:, :, 0], pictures[:, :, -1]):
            assert border.max() == 0


def test_picture_shows_the_labelled_object(cards):
    # Crop the object, scale it to a common box, and find the most similar of the 20 drawings.
    def crop(picture):
        rows, columns = np.flatnonzero(picture.max(1) > 127), np.flatnonzero(picture.max(0) > 127)
        pick_rows = np.linspace(rows[0], rows[-1], 48).round().astype(int)
        pick_columns = np.linspace(columns[0], columns[-1], 48).round().astype(int)
        return picture[np.ix_(pick_rows, pick_columns)]

    drawings = [crop(draw_object(name, 256)) for name in OBJECTS]
    for picture, o in zip(cards["pictures"][256], cards["picture_object"]):
        assert np.argmin([difference(crop(picture), d) for d in drawings]) == o


def test_both_sizes_show_the_same_scene(cards):
    small, large = cards["pictures"][32], cards["pictures"][256]
    averaged = large.reshape(320, 32, 8, 32, 8).mean(axis=(2, 4))
    assert np.abs(averaged - small).max() <= 2  # rounding only


def test_sizes_do_not_change_the_jitter():
    both, one = make_cards(3), make_cards(3, sizes=(32,))
    assert np.array_equal(both["pictures"][32], one["pictures"][32])


@pytest.mark.parametrize("seed", SEEDS)
def test_object_folds(seed, cards):
    folds = object_folds(seed)
    assert len(folds) == 5
    assert sorted(np.concatenate([test for _, test in folds])) == list(range(20))
    for train, test in folds:
        assert not set(train) & set(test)
        assert sorted([*train, *test]) == list(range(20))
        for ids in (train, test):
            sides = cards["picture_side"][np.isin(cards["picture_object"], ids)]
            assert np.bincount(sides, minlength=4).tolist() == [4 * len(ids)] * 4


def test_object_folds_follow_the_seed():
    tests = [[test.tolist() for _, test in object_folds(seed)] for seed in (0, 0, 1)]
    assert tests[0] == tests[1] != tests[2]


def test_caption_folds():
    folds = [(train.tolist(), test.tolist()) for train, test in caption_folds()]
    assert folds == [([1, 2], [0]), ([0, 2], [1]), ([0, 1], [2])]


def test_bad_requests_stop():
    with pytest.raises(ValueError):
        make_cards(0, jitter=0)
    with pytest.raises(ValueError):
        object_folds(0, k=21)
    with pytest.raises(KeyError):
        draw_object("arrow", 32)
