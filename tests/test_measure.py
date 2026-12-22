"""Every ruler must pass a good fake teacher and fail a bad one. `pytest -s` prints the numbers.

"Near chance" means: the average over SEEDS freshly drawn teachers is within TOLERANCE of chance.
"""
import numpy as np
import pytest

from jepa_play import measure

OBJECTS, SIDES, COPIES, DIM = 20, 4, 3, 64
LEFT, RIGHT = 0, 1
OPPOSITES = [(0, 1), (2, 3)]  # left/right, top/bottom
SEEDS = 40
TOLERANCE = 0.05
NOISE = 0.1

# Rows are ordered by copy, so the first 80 rows hold every recipe once. A copy is a wording or a jittered picture.
OBJECT_IDS = np.tile(np.repeat(np.arange(OBJECTS), SIDES), COPIES)
SIDE_IDS = np.tile(np.arange(SIDES), OBJECTS * COPIES)
ONE = slice(0, OBJECTS * SIDES)


def teacher(kind, seed, dim=DIM):
    """Return (text, image) vectors, one row per id above."""
    rng = np.random.default_rng(seed)
    objects = rng.normal(size=(OBJECTS, dim))[OBJECT_IDS]
    sides = rng.normal(size=(SIDES, dim))[SIDE_IDS]
    image_sides = rng.normal(size=(SIDES, dim))[SIDE_IDS]
    axes = rng.normal(size=(2, dim))[SIDE_IDS // 2]  # left = right and top = bottom
    text = image = {
        "good": objects + sides,
        "offset": objects + sides + 30 * rng.normal(size=dim),
        "object only": objects,
        "axis only": objects + axes,
        "random pair": rng.normal(size=(OBJECTS, SIDES, dim))[OBJECT_IDS, SIDE_IDS],
        "two languages": objects + sides,
    }[kind]
    if kind == "two languages":
        image = objects + image_sides
    return text + NOISE * rng.normal(size=text.shape), image + NOISE * rng.normal(size=image.shape)


def probe(vectors, seed, **options):
    return measure.linear_probe(vectors, OBJECT_IDS, SIDE_IDS, OPPOSITES, seed=seed, **options)["accuracy"]


def full_retrieve(text, image):
    return measure.retrieve(image, OBJECT_IDS, SIDE_IDS, text[ONE], OBJECT_IDS[ONE], SIDE_IDS[ONE], OPPOSITES)


def retrieve(text, image):
    return full_retrieve(text, image)["accuracy"]


def transfer(text, image):
    result = measure.transfer_direction(text, OBJECT_IDS, SIDE_IDS, image, OBJECT_IDS, SIDE_IDS, LEFT, RIGHT)
    return result["accuracy"], result["same_object_pairs"]


def analogy(text):
    result = measure.analogy(text[ONE], OBJECT_IDS[ONE], SIDE_IDS[ONE], LEFT, RIGHT)
    return result["accuracy"], result["lazy_accuracy"]


def average(name, function, seeds=SEEDS):
    """Mean over seeds of whatever numbers `function(seed)` returns."""
    values = np.array([function(seed) for seed in range(seeds)], dtype=float)
    mean, error = values.mean(axis=0), values.std(axis=0, ddof=1) / np.sqrt(seeds)
    print(f"\n{name}: mean {np.round(mean, 3)}, standard error {np.round(error, 3)}, {seeds} seeds")
    return mean


def main_groups(vectors):
    groups = measure.cosine_groups(vectors, OBJECT_IDS, SIDE_IDS, OPPOSITES)
    return [groups[name]["mean"] for name in ("same_object_opposite_side", "other_object_same_side", "same_meaning")]


def near(value, chance):
    return np.all(np.abs(np.asarray(value) - chance) < TOLERANCE)


def test_good_teacher_passes_everything():
    def scores(seed):
        text, image = teacher("good", seed)
        return retrieve(text, image), probe(text, seed), probe(image, seed), *transfer(text, image), analogy(text)[0]

    result = average("good: retrieve, probe text, probe image, transfer, transfer pairs, analogy", scores, seeds=20)
    assert (result > 0.95).all()


def test_offset_hides_the_groups_until_the_mean_is_removed():
    training = OBJECT_IDS < 16

    def scores(seed):
        _, image = teacher("offset", seed)
        raw = main_groups(image)
        centred = measure.subtract_mean(image, image[training].mean(axis=0))
        return *raw, *main_groups(centred), probe(image, seed)

    result = average("offset: 3 raw cosines, 3 centred cosines, probe", scores, seeds=20)
    assert (result[:3] > 0.99).all()
    assert result[5] - max(result[3], result[4]) > 0.4  # same meaning stands clear of the other two groups
    assert result[6] > 0.95


def test_object_only_teacher_is_at_chance():
    def scores(seed):
        text, image = teacher("object only", seed)
        return retrieve(text, image), probe(text, seed), probe(image, seed), *transfer(text, image), *analogy(text)

    result = average(
        "object only: retrieve, probe text, probe image, transfer, transfer pairs, analogy, lazy analogy", scores
    )
    assert near(result[:3], 1 / 4)
    assert near(result[3:5], 1 / 2)
    assert near(result[5:7], 1 / 3)  # three star captions are left, so a third is free


def test_memorised_pairs_fail_on_unseen_objects():
    def scores(seed):
        text, image = teacher("random pair", seed)
        # Giving every picture its own "object" turns the split by object into a split by picture.
        by_picture = measure.linear_probe(image, np.arange(len(image)), SIDE_IDS, OPPOSITES, seed=seed)["accuracy"]
        return probe(image, seed), by_picture, *transfer(text, image)

    result = average("random pair: probe by object, probe by picture, transfer, transfer pairs", scores)
    assert near(result[0], 1 / 4)
    assert result[1] > 0.8
    assert near(result[2:], 1 / 2)


def test_two_languages_probe_works_but_comparison_fails():
    # One draw is all or nothing (the two side vectors happen to agree or not), so this needs more seeds.
    probes = average(
        "two languages: probe text, probe image",
        lambda seed: [probe(vectors, seed) for vectors in teacher("two languages", seed)],
        seeds=20,
    )
    assert (probes > 0.95).all()

    def comparisons(seed):
        text, image = teacher("two languages", seed)
        return retrieve(text, image), *transfer(text, image)

    result = average("two languages: retrieve, transfer, transfer pairs", comparisons, seeds=400)
    assert near(result[0], 1 / 4)
    assert near(result[1:], 1 / 2)


@pytest.mark.parametrize("kind", ["good", "offset", "object only", "axis only", "random pair", "two languages"])
def test_shuffled_labels_are_at_chance(kind):
    result = average(
        f"shuffled, {kind}: probe image",
        lambda seed: probe(teacher(kind, seed)[1], seed, shuffle_labels=True),
    )
    assert near(result, 1 / 4)


def test_probe_at_teacher_size():
    """768 dimensions against 64 training recipes: more unknowns than rows."""
    rows = {"object_ids": OBJECT_IDS[ONE], "side_ids": SIDE_IDS[ONE], "opposites": OPPOSITES}

    def scores(seed):
        good, bad = teacher("good", seed, 768)[1][ONE], teacher("random pair", seed, 768)[1][ONE]
        return [measure.linear_probe(v, **rows, seed=seed)["accuracy"] for v in (good, bad)]

    result = average("768-d, one picture per recipe: probe good, probe random pair", scores, seeds=20)
    assert result[0] > 0.95
    assert near(result[1], 1 / 4)


def test_ridge_matches_the_textbook_formula():
    rng = np.random.default_rng(0)
    x, y, new = rng.normal(size=(30, 5)) + 3, rng.normal(size=(30, 2)), rng.normal(size=(4, 5))
    centred = x - x.mean(axis=0)
    penalty = 0.5 * (centred**2).sum() / len(x)
    weights = np.linalg.solve(centred.T @ centred + penalty * np.eye(5), centred.T @ (y - y.mean(axis=0)))
    expected = (new - x.mean(axis=0)) @ weights + y.mean(axis=0)
    np.testing.assert_allclose(measure._ridge_scores(x, y, new, [0.5])[0], expected)


def test_folds_never_share_an_object():
    masks = measure._object_folds(OBJECT_IDS, 5, np.random.default_rng(0))
    assert (np.sum(masks, axis=0) == 1).all()  # every row is tested once
    for test in masks:
        assert not set(OBJECT_IDS[test]) & set(OBJECT_IDS[~test])


def test_ties_are_wrong():
    same = np.ones((len(OBJECT_IDS), DIM))
    assert retrieve(same, same) == 0
    assert probe(same, 0) == 0
    assert transfer(same, same) == (0, 0)
    assert analogy(same) == (0, 0)
    # Four equal captions per object, without noise.
    exact = np.random.default_rng(0).normal(size=(OBJECTS, DIM))[OBJECT_IDS]
    assert retrieve(exact, exact) == 0


def test_reports_per_side_and_per_fold():
    """A teacher that cannot tell top from bottom must show it in the per-side numbers."""
    rng = np.random.default_rng(0)
    side_vectors = rng.normal(size=(SIDES, DIM))
    side_vectors[3] = side_vectors[2]
    vectors = rng.normal(size=(OBJECTS, DIM))[OBJECT_IDS] + side_vectors[SIDE_IDS]
    vectors += NOISE * rng.normal(size=vectors.shape)
    result = measure.linear_probe(vectors, OBJECT_IDS, SIDE_IDS, OPPOSITES)
    assert min(result["per_side"][0], result["per_side"][1]) > 0.95
    assert max(result["per_side"][2], result["per_side"][3]) < 0.8
    assert len(result["per_fold"]) == len(result["penalties"]) == 5
    assert result["commonest_side"] == 0.25
    assert result["opposites"]["0 vs 1"]["accuracy"] > 0.95
    assert result["opposites"]["2 vs 3"]["accuracy"] < 0.8


def test_cosine_groups_by_hand():
    # Two objects, two sides, and a second wording of the first recipe.
    vectors = [[1, 0], [0, 1], [1, 0], [1, 1], [2, 0]]
    result = measure.cosine_groups(vectors, [0, 0, 1, 1, 0], [0, 1, 0, 1, 0], [(0, 1)])
    diagonal = 1 / np.sqrt(2)
    assert {name: group["pairs"] for name, group in result.items()} == {
        "same_object_opposite_side": 3,
        "same_object_quarter_turn": 0,
        "other_object_same_side": 3,
        "same_meaning": 1,
        "same_object, 0 vs 1": 3,
    }
    assert result["same_object_opposite_side"]["mean"] == pytest.approx(diagonal / 3)  # 0, diagonal, 0
    assert result["same_object_opposite_side"]["spread"] == pytest.approx(np.std([0, diagonal, 0]))
    assert result["other_object_same_side"]["mean"] == pytest.approx((1 + diagonal + 1) / 3)
    assert result["same_meaning"]["mean"] == pytest.approx(1)


def test_cosine_groups_keep_opposites_and_quarter_turns_apart():
    # One object. left = right; top is opposite to bottom; every quarter turn is a right angle.
    result = measure.cosine_groups([[1, 0], [1, 0], [0, 1], [0, -1]], [0] * 4, [0, 1, 2, 3], OPPOSITES)
    assert result["same_object, 0 vs 1"]["mean"] == pytest.approx(1)
    assert result["same_object, 2 vs 3"]["mean"] == pytest.approx(-1)
    assert result["same_object_opposite_side"]["mean"] == pytest.approx(0)
    assert result["same_object_quarter_turn"]["mean"] == pytest.approx(0)
    assert result["same_object_opposite_side"]["pairs"] == 2
    assert result["same_object_quarter_turn"]["pairs"] == 4


def test_axis_only_teacher_is_caught():
    """It tells left/right from top/bottom, but not left from right. Four-way accuracy says 50 %, chance is 25 %."""

    def scores(seed):
        text, image = teacher("axis only", seed)
        found = full_retrieve(text, image)
        probed = measure.linear_probe(image, OBJECT_IDS, SIDE_IDS, OPPOSITES, seed=seed)
        groups = main_groups(image - image.mean(axis=0))
        opposite = [r["opposites"][pair]["accuracy"] for r in (found, probed) for pair in ("0 vs 1", "2 vs 3")]
        return found["accuracy"], probed["accuracy"], *opposite, *transfer(text, image), *analogy(text), groups[0]

    result = average(
        "axis only: retrieve, probe image, retrieve l/r, retrieve t/b, probe l/r, probe t/b, transfer, transfer pairs, "
        "analogy, lazy analogy, opposite-side cosine",
        scores,
    )
    assert near(result[:2], 1 / 2)  # looks like knowledge
    assert near(result[2:8], 1 / 2)  # chance, once opposites are compared directly
    assert (result[8:10] > 0.95).all()  # analogy passes, and the lazy search gives it away
    assert result[10] > 0.95  # left and right are nearly the same vector


def test_opposites_are_perfect_for_a_good_teacher():
    text, image = teacher("good", 0)
    for result in (full_retrieve(text, image), measure.linear_probe(image, OBJECT_IDS, SIDE_IDS, OPPOSITES)):
        assert [pair["accuracy"] for pair in result["opposites"].values()] == [1, 1]


def test_scores_per_object():
    """A teacher that knows the side only for objects 0 to 9 must show exactly that."""
    text, image = teacher("good", 0)
    image[OBJECT_IDS >= 10] = teacher("object only", 1)[1][OBJECT_IDS >= 10]
    for result in (full_retrieve(text, image), measure.linear_probe(image, OBJECT_IDS, SIDE_IDS, OPPOSITES)):
        per_object = result["per_object"]
        assert list(per_object) == list(range(OBJECTS))
        assert min(per_object[i] for i in range(10)) > 0.9
        assert np.mean([per_object[i] for i in range(10, 20)]) < 0.6
        assert np.mean(list(per_object.values())) == pytest.approx(result["accuracy"])
        for pair in result["opposites"].values():
            assert np.mean(list(pair["per_object"].values())) == pytest.approx(pair["accuracy"])


def test_probe_can_leave_one_object_out():
    _, image = teacher("good", 0)
    result = measure.linear_probe(image[ONE], OBJECT_IDS[ONE], SIDE_IDS[ONE], OPPOSITES, folds=OBJECTS)
    assert len(result["per_fold"]) == OBJECTS
    assert result["accuracy"] > 0.95


def test_object_interval():
    # All rows of an object agree, so only the number of objects counts.
    low, high = measure.object_interval({i: float(i < 10) for i in range(20)})
    assert low == pytest.approx(0.5 - 2.093 * 0.513 / np.sqrt(20), abs=0.005)
    assert high == pytest.approx(0.5 + 2.093 * 0.513 / np.sqrt(20), abs=0.005)
    assert measure.object_interval({0: 1.0, 1: 1.0}) == (1, 1)
    with pytest.raises(ValueError, match="two objects"):
        measure.object_interval({0: 1.0})


def test_shuffled_probes_report_their_spread():
    _, image = teacher("good", 0)
    result = measure.shuffled_probes(image, OBJECT_IDS, SIDE_IDS, OPPOSITES, runs=40)
    print(f"\n40 shuffles of one teacher: mean {result['mean']:.3f}, spread {result['spread']:.3f}")
    assert len(set(result["accuracies"])) > 10  # the runs really differ
    assert result["mean"] == pytest.approx(np.mean(result["accuracies"]))
    assert result["spread"] == pytest.approx(np.std(result["accuracies"], ddof=1))
    assert near(result["mean"], 1 / 4)
    for pair in result["opposites"].values():
        assert near(pair["mean"], 1 / 2)


def test_wide_vectors_give_the_same_probe():
    """More dimensions than rows: the probe rotates them into fewer. The scores must not change."""
    x = np.random.default_rng(0).normal(size=(30, 200))
    y = np.eye(3)[np.arange(30) % 3]
    small = measure._fewer_dimensions(x)
    assert small.shape == (30, 30)
    full = measure._ridge_scores(x[:20], y[:20], x[20:], measure.PENALTIES)
    np.testing.assert_allclose(measure._ridge_scores(small[:20], y[:20], small[20:], measure.PENALTIES), full)


def test_transfer_ignores_the_sides_it_does_not_compare():
    """Top and bottom both lie far towards "left". The left/right direction is still perfect."""
    rng = np.random.default_rng(0)
    along = np.array([1, -1, 3, 3])[SIDE_IDS]
    vectors = along[:, None] * np.eye(DIM)[0] + NOISE * rng.normal(size=(len(SIDE_IDS), DIM))
    result = measure.transfer_direction(vectors, OBJECT_IDS, SIDE_IDS, vectors, OBJECT_IDS, SIDE_IDS, LEFT, RIGHT)
    assert result["accuracy"] == result["same_object_pairs"] == 1
    assert set(result["per_object"].values()) == {1.0}


def test_average_vector_score_by_hand():
    result = measure.average_vector_score([[1, 0], [0, 1]], [[1, 0], [1, 1]])
    assert result["cosine"] == pytest.approx((1 / np.sqrt(2) + 1) / 2)
    assert result["mean_squared_error"] == pytest.approx(0.25)


def test_bad_input_stops():
    good = np.ones((len(OBJECT_IDS), DIM))
    with pytest.raises(ValueError, match="NaN"):
        measure.cosine_groups(np.full_like(good, np.nan), OBJECT_IDS, SIDE_IDS, OPPOSITES)
    with pytest.raises(ValueError, match="zero vector"):
        measure.cosine_groups(0 * good, OBJECT_IDS, SIDE_IDS, OPPOSITES)
    with pytest.raises(ValueError, match="one row"):  # three wordings at once
        measure.analogy(good, OBJECT_IDS, SIDE_IDS, LEFT, RIGHT)
    with pytest.raises(ValueError, match="ids"):
        measure.linear_probe(good, OBJECT_IDS[:-1], SIDE_IDS, OPPOSITES)
    with pytest.raises(ValueError, match="opposites"):  # top and bottom are missing
        measure.linear_probe(good, OBJECT_IDS, SIDE_IDS, [(0, 1)])


def lopsided(top_and_bottom):
    """Left = +1, right = -1 on one axis, and top and bottom both at one place further along it."""
    along = np.array([1, -1, top_and_bottom, top_and_bottom])[SIDE_IDS]
    noise = NOISE * np.random.default_rng(0).normal(size=(len(SIDE_IDS), DIM))
    return along[:, None] * np.eye(DIM)[0] + noise


@pytest.mark.parametrize("place", [0, 3, 10])
def test_probe_ignores_the_sides_it_does_not_compare(place):
    result = measure.linear_probe(lopsided(place), OBJECT_IDS, SIDE_IDS, OPPOSITES)
    assert result["opposites"]["0 vs 1"]["accuracy"] == 1
    assert result["opposites"]["2 vs 3"]["accuracy"] < 0.8


def test_shuffles_differ_between_seeds():
    _, image = teacher("good", 0)
    runs = [
        measure.shuffled_probes(image[ONE], OBJECT_IDS[ONE], SIDE_IDS[ONE], OPPOSITES, runs=12, seed=seed)["accuracies"]
        for seed in (0, 1)
    ]
    assert runs[0][1:] != runs[1][:-1]  # they used to be the same shuffles, moved by one


def test_halfway_point_comes_from_other_objects():
    # Object 0 lies at +0.75 and object 1 at -0.75. With its own images in the halfway point, each would score 100 %.
    images = [[1.75], [-0.25], [0.25], [-1.75]]
    texts = [[1.0], [-1.0]] * 2
    ids = [0, 0, 1, 1], [0, 1, 0, 1]
    result = measure.transfer_direction(texts, *ids, images, *ids, LEFT, RIGHT)
    assert result["accuracy"] == 0.5
    assert result["same_object_pairs"] == 1


def test_subtract_mean_uses_the_mean_it_is_given():
    np.testing.assert_array_equal(measure.subtract_mean([[1, 2], [3, 6]], [1, 1]), [[0, 1], [2, 5]])


def test_retrieve_compares_with_captions_of_the_same_object():
    text, image = teacher("random pair", 0)  # the sides of one object say nothing about another
    assert retrieve(text, image) > 0.95


def test_retrieve_names_the_right_side():
    text, image = teacher("good", 0)
    image[SIDE_IDS == LEFT] *= -1  # only left pictures are wrong
    per_side = full_retrieve(text, image)["per_side"]
    assert per_side[LEFT] < 0.2
    assert min(per_side[side] for side in (1, 2, 3)) > 0.95


@pytest.mark.parametrize("scale", [1e-10, 1, 1e10])
def test_transfer_does_not_depend_on_vector_length(scale):
    text, image = teacher("good", 0)
    assert transfer(text, scale * image) == transfer(text, image) == (1, 1)
    same_for_both_sides = scale * teacher("object only", 0)[1]
    same_for_both_sides[SIDE_IDS == RIGHT] = same_for_both_sides[SIDE_IDS == LEFT]
    assert transfer(text, same_for_both_sides)[0] < 0.7
    assert transfer(text, scale * np.ones_like(image)) == (0, 0)  # exact ties stay wrong
