"""Rulers for idea 07: does a set of vectors know left from right?

Everything takes plain arrays: vectors [n, d], object_ids [n], side_ids [n]. A recipe is one (object, side) pair.
`opposites` lists the pairs of opposite sides, for example [(left, right), (top, bottom)]. A teacher that knows only the
axis (left = right, top = bottom) scores 50 % on four sides. So read the scores under "opposites" too: there chance is
50 %.
Everything returns numbers. A tie is never counted as a right answer, so vectors that are all equal score 0, not chance.
The arithmetic is numpy float64 on the CPU, whatever precision the vectors arrive in.
"""
import numpy as np

# Scores around size 1 that are closer than this are a tie. Rounding alone can make equal vectors differ by about 1e-16.
TIE = 1e-9
# Ridge penalties to try, as multiples of the average squared length of a centred training row.
PENALTIES = 10.0 ** np.arange(-4, 3)


def _as_vectors(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim != 2 or len(vectors) == 0:
        raise ValueError(f"expected vectors [n, d] with n > 0, got shape {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise ValueError("vectors contain NaN or infinity")
    return vectors


def _as_ids(ids, n):
    ids = np.asarray(ids)
    if ids.shape != (n,):
        raise ValueError(f"expected {n} ids, got shape {ids.shape}")
    return ids


def _unit(vectors):
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (lengths == 0).any():
        raise ValueError("a zero vector has no direction, so it has no cosine")
    return vectors / lengths


def _wins(scores, right):
    """For each row of scores [n, choices]: does the right column beat every other one by more than a tie?"""
    rows = np.arange(len(scores))
    others = scores.copy()
    others[rows, right] = -np.inf
    return scores[rows, right] > others.max(axis=1) + TIE


def _mean_per_id(correct, ids):
    return {one.item(): float(correct[ids == one].mean()) for one in np.unique(ids)}


def _check_opposites(opposites, sides):
    if sorted(side for pair in opposites for side in pair) != sorted(sides.tolist()):
        raise ValueError(f"opposites {opposites} must name each of the sides {sides.tolist()} exactly once")


def _score_opposites(scores, labels, sides, object_ids, opposites):
    """Compare only two opposite sides, on the rows that show one of them. `scores` is [n, sides]."""
    result = {}
    for a, b in opposites:
        columns = np.searchsorted(sides, [a, b])
        rows = np.isin(labels, columns)
        correct = _wins(scores[rows][:, columns], (labels[rows] == columns[1]).astype(int))
        result[f"{a} vs {b}"] = {
            "accuracy": float(correct.mean()),
            "per_object": _mean_per_id(correct, object_ids[rows]),
        }
    return result


def _recipe_table(object_ids, side_ids):
    """Row number of every recipe, as [objects, sides]. Each recipe must have exactly one row."""
    objects, object_index = np.unique(object_ids, return_inverse=True)
    sides, side_index = np.unique(side_ids, return_inverse=True)
    counts = np.zeros((len(objects), len(sides)), dtype=int)
    np.add.at(counts, (object_index, side_index), 1)
    if (counts != 1).any():
        raise ValueError("need exactly one row for every object and side; pass one wording at a time")
    table = np.empty_like(counts)
    table[object_index, side_index] = np.arange(len(object_ids))
    return objects, sides, table


def subtract_mean(vectors, mean):
    """Remove a shared offset. Fit `mean` on training rows only, then use it on all rows."""
    return _as_vectors(vectors) - np.asarray(mean, dtype=np.float64)


def cosine_groups(vectors, object_ids, side_ids, opposites):
    """Measures 1 and 2: mean, spread (standard deviation) and number of pairs for each kind of pair.

    `same_object_opposite_side` pools all opposites; `same_object, a vs b` shows each pair of opposites alone.
    For measure 2, pass the vectors through `subtract_mean` first.
    With several wordings per recipe, the groups also mix wordings. To compare sides alone, pass one wording;
    `same_meaning` then has no pairs and reports NaN.
    """
    vectors = _as_vectors(vectors)
    object_ids, side_ids = _as_ids(object_ids, len(vectors)), _as_ids(side_ids, len(vectors))
    _check_opposites(opposites, np.unique(side_ids))
    unit = _unit(vectors)
    first, second = np.triu_indices(len(vectors), k=1)  # every pair once, never a row with itself
    cosines = (unit @ unit.T)[first, second]
    same_object = object_ids[first] == object_ids[second]
    same_side = side_ids[first] == side_ids[second]
    opposite = {}
    for a, b in opposites:
        one_way = (side_ids[first] == a) & (side_ids[second] == b)
        other_way = (side_ids[first] == b) & (side_ids[second] == a)
        opposite[f"same_object, {a} vs {b}"] = same_object & (one_way | other_way)
    any_opposite = np.any(list(opposite.values()), axis=0)
    groups = {
        "same_object_opposite_side": any_opposite,
        "same_object_quarter_turn": same_object & ~same_side & ~any_opposite,
        "other_object_same_side": ~same_object & same_side,
        "same_meaning": same_object & same_side,
        **opposite,
    }
    return {
        name: {
            "mean": float(cosines[pairs].mean()) if pairs.any() else float("nan"),
            "spread": float(cosines[pairs].std()) if pairs.any() else float("nan"),
            "pairs": int(pairs.sum()),
        }
        for name, pairs in groups.items()
    }


def retrieve(image_vectors, image_object_ids, image_side_ids, text_vectors, text_object_ids, text_side_ids, opposites):
    """Measure 3: for each image, is the right side caption of the same object the closest by cosine?

    Needs one caption per recipe, so call it once per wording. Chance is 1 / number of sides.
    "opposites" asks the same with only two captions to choose from.
    """
    images, texts = _as_vectors(image_vectors), _as_vectors(text_vectors)
    image_object_ids = _as_ids(image_object_ids, len(images))
    image_side_ids = _as_ids(image_side_ids, len(images))
    objects, sides, table = _recipe_table(_as_ids(text_object_ids, len(texts)), _as_ids(text_side_ids, len(texts)))
    if not (np.isin(image_object_ids, objects).all() and np.isin(image_side_ids, sides).all()):
        raise ValueError("an image has an object or side without a caption")
    _check_opposites(opposites, sides)

    captions = _unit(texts)[table[np.searchsorted(objects, image_object_ids)]]  # [images, sides, d]
    cosines = np.einsum("nd,nsd->ns", _unit(images), captions)
    labels = np.searchsorted(sides, image_side_ids)
    correct = _wins(cosines, labels)
    return {
        "accuracy": float(correct.mean()),
        "per_side": _mean_per_id(correct, image_side_ids),
        "per_object": _mean_per_id(correct, image_object_ids),
        "opposites": _score_opposites(cosines, labels, sides, image_object_ids, opposites),
        "chance": 1 / len(sides),
    }


def _object_folds(object_ids, folds, rng):
    """Boolean test masks. All rows of one object are always in the same fold."""
    objects = rng.permutation(np.unique(object_ids))
    if len(objects) < folds:
        raise ValueError(f"{len(objects)} objects cannot fill {folds} folds")
    return [np.isin(object_ids, part) for part in np.array_split(objects, folds)]


def _ridge_scores(train_x, train_y, test_x, penalties):
    """Closed-form ridge with a free intercept. Returns scores [penalties, test rows, sides]."""
    mean_x, mean_y = train_x.mean(axis=0), train_y.mean(axis=0)
    u, s, vt = np.linalg.svd(train_x - mean_x, full_matrices=False)
    scale = max((s**2).sum() / len(train_x), np.finfo(float).tiny)  # never zero, even if all rows are equal
    test_in_basis = (test_x - mean_x) @ vt.T
    target_in_basis = u.T @ (train_y - mean_y)
    shrink = s / (s**2 + scale * np.asarray(penalties)[:, None])  # [penalties, rank]
    return np.stack([(test_in_basis * one) @ target_in_basis + mean_y for one in shrink])


def _fewer_dimensions(vectors):
    """Rotate [n, d] with d > n into [n, n]. No dot product changes, so ridge gives the same scores, only faster."""
    return np.linalg.qr(vectors.T, mode="r").T if vectors.shape[1] > len(vectors) else vectors


def _held_out_probe(vectors, object_ids, labels, folds, rng):
    """Fit and score a ridge probe, one fold of objects at a time. `labels` are 0, 1, ... up to the number of sides."""
    one_hot = np.eye(labels.max() + 1)[labels]
    correct = np.zeros(len(vectors), dtype=bool)
    per_fold, chosen = [], []
    for test in _object_folds(object_ids, folds, rng):
        train = np.flatnonzero(~test)
        # Choose the penalty without looking at the test objects.
        inner_correct = np.zeros(len(PENALTIES))
        inner_folds = min(folds, len(np.unique(object_ids[train])))
        for inner_test in _object_folds(object_ids[train], inner_folds, rng):
            fit, check = train[~inner_test], train[inner_test]
            for i, scores in enumerate(_ridge_scores(vectors[fit], one_hot[fit], vectors[check], PENALTIES)):
                inner_correct[i] += _wins(scores, labels[check]).sum()
        penalty = PENALTIES[np.flatnonzero(inner_correct == inner_correct.max())[-1]]  # equal: the stronger penalty
        scores = _ridge_scores(vectors[train], one_hot[train], vectors[test], [penalty])[0]
        correct[test] = _wins(scores, labels[test])
        per_fold.append(float(correct[test].mean()))
        chosen.append(float(penalty))
    return correct, per_fold, chosen


def _rename_sides(labels, object_ids, rng):
    """Give the sides of each object new names at random. Rows of one recipe keep a common name."""
    labels, number = labels.copy(), labels.max() + 1
    for one in np.unique(object_ids):
        rows = object_ids == one
        labels[rows] = rng.permutation(number)[labels[rows]]
    return labels


def linear_probe(vectors, object_ids, side_ids, opposites, folds=5, seed=0, shuffle_labels=False):
    """Measure 4: can a linear map read the side of objects it never saw?

    Ridge on one-hot sides. The penalty is chosen by a second split by object inside the training part.
    "opposites" comes from separate probes, each trained only on the rows of its two sides. The four-way probe must not
    be reused there: where top and bottom lie would move its line between left and right.
    `shuffle_labels=True` is the control: it renames the sides at random, separately for each object. Rows of one recipe
    keep a common label and objects stay balanced, so the expected score is exactly chance unless objects leak.
    One shuffled run is far too noisy to be the control: use `shuffled_probes`.
    `folds` may be as large as the number of objects (leave one object out).
    """
    vectors = _fewer_dimensions(_as_vectors(vectors))
    object_ids, side_ids = _as_ids(object_ids, len(vectors)), _as_ids(side_ids, len(vectors))
    rng = np.random.default_rng(seed)
    sides, labels = np.unique(side_ids, return_inverse=True)
    _check_opposites(opposites, sides)

    def run(rows, labels):
        objects = object_ids[rows]
        if shuffle_labels:
            labels = _rename_sides(labels, objects, rng)
        return labels, *_held_out_probe(vectors[rows], objects, labels, folds, rng)

    labels, correct, per_fold, chosen = run(np.arange(len(vectors)), labels)
    pairs = {}
    for a, b in opposites:
        rows = np.flatnonzero(np.isin(side_ids, [a, b]))
        _, pair_correct, _, _ = run(rows, (side_ids[rows] == b).astype(int))
        pairs[f"{a} vs {b}"] = {
            "accuracy": float(pair_correct.mean()),
            "per_object": _mean_per_id(pair_correct, object_ids[rows]),
        }
    return {
        "accuracy": float(correct.mean()),
        "per_fold": per_fold,
        "per_side": _mean_per_id(correct, sides[labels]),
        "per_object": _mean_per_id(correct, object_ids),
        "opposites": pairs,
        "commonest_side": float(np.bincount(labels).max() / len(labels)),  # score of always saying one side
        "penalties": chosen,
    }


def shuffled_probes(vectors, object_ids, side_ids, opposites, runs=40, folds=5, seed=0):
    """The control for measure 4: many probes with shuffled labels. `spread` is the standard deviation between runs.

    Compare the real probe with the whole list `accuracies`, not with one run.
    Different seeds give different shuffles, so several card seeds have independent controls.
    """
    vectors = _fewer_dimensions(_as_vectors(vectors))  # once here, not once per run
    results = [
        linear_probe(vectors, object_ids, side_ids, opposites, folds, [seed, run], shuffle_labels=True)
        for run in range(runs)
    ]

    def summary(accuracies):
        spread = float(np.std(accuracies, ddof=1))
        return {"mean": float(np.mean(accuracies)), "spread": spread, "accuracies": accuracies}

    return {
        **summary([result["accuracy"] for result in results]),
        "opposites": {
            pair: summary([result["opposites"][pair]["accuracy"] for result in results])
            for pair in results[0]["opposites"]
        },
    }


def object_interval(per_object):
    """95 % interval (low, high) for the mean score, from a "per_object" result. Objects are the independent units.

    Student's t interval. It has no width if all objects score the same.
    Too narrow for a probe, because the folds share training objects: with shuffled labels on the 32x32 cards it missed
    chance in 35 of 200 runs, not in 10. So never call a probe better than chance from this alone. The real score must
    also stand clear of the `shuffled_probes`.
    """
    scores = np.array(list(per_object.values()), dtype=float)
    if len(scores) < 2:
        raise ValueError("an interval needs at least two objects")
    # The 97.5 % point of Student's t, by simulation because there is no scipy here. Good to about 0.01.
    width = np.quantile(np.random.default_rng(0).standard_t(len(scores) - 1, 1_000_000), 0.975)
    half = width * scores.std(ddof=1) / np.sqrt(len(scores))
    return float(scores.mean() - half), float(scores.mean() + half)


def transfer_direction(
    text_vectors, text_object_ids, text_side_ids, image_vectors, image_object_ids, image_side_ids, side_a, side_b
):
    """Measure 5: does the direction `side_a - side_b` from text separate the images of those two sides?

    An image counts as side_a if it lies beyond the halfway point between the two sides' mean images. Other sides play
    no part, because they may lie anywhere along the direction. `same_object_pairs` needs no halfway point: of two
    images of one object, is the side_a image further along the direction? Chance is 50 % for both.
    The direction and the halfway point used for an object come from all other objects. Otherwise a teacher that only
    memorised its recipes would pass. The direction uses text alone; only the halfway point uses image labels.
    """
    texts, images = _as_vectors(text_vectors), _as_vectors(image_vectors)
    text_object_ids, text_side_ids = _as_ids(text_object_ids, len(texts)), _as_ids(text_side_ids, len(texts))
    image_object_ids, image_side_ids = _as_ids(image_object_ids, len(images)), _as_ids(image_side_ids, len(images))
    text_is_a, text_is_b = text_side_ids == side_a, text_side_ids == side_b
    image_is_a, image_is_b = image_side_ids == side_a, image_side_ids == side_b

    tie = TIE * np.linalg.norm(images, axis=1).max()  # relative, so the length of the image vectors does not matter
    correct = {side_a: [], side_b: []}
    pairs, per_object = [], {}
    for one in np.unique(image_object_ids):
        text_other, image_own = text_object_ids != one, image_object_ids == one
        text_a, text_b = texts[text_other & text_is_a], texts[text_other & text_is_b]
        train_a, train_b = images[~image_own & image_is_a], images[~image_own & image_is_b]
        image_a, image_b = images[image_own & image_is_a], images[image_own & image_is_b]
        if min(len(part) for part in (text_a, text_b, train_a, train_b, image_a, image_b)) == 0:
            raise ValueError(f"object {one}: both sides need an image, and captions and images from other objects")
        direction = text_a.mean(axis=0) - text_b.mean(axis=0)
        length = np.linalg.norm(direction)
        direction = direction / length if length > 0 else direction  # no direction: everything ties
        halfway = (train_a.mean(axis=0) + train_b.mean(axis=0)) / 2
        along_a, along_b = (image_a - halfway) @ direction, (image_b - halfway) @ direction
        right_a, right_b = along_a > tie, along_b < -tie
        correct[side_a].extend(right_a)
        correct[side_b].extend(right_b)
        per_object[one.item()] = float(np.mean([*right_a, *right_b]))
        pairs.extend((along_a[:, None] > along_b[None, :] + tie).ravel())
    return {
        "accuracy": float(np.mean(correct[side_a] + correct[side_b])),
        "per_side": {side: float(np.mean(hits)) for side, hits in correct.items()},
        "per_object": per_object,
        "same_object_pairs": float(np.mean(pairs)),
        "chance": 0.5,
    }


def analogy(vectors, object_ids, side_ids, side_a, side_b):
    """Measure 6: is `star a` the nearest to `ball a - ball b + star b`, without the three inputs?

    Tries every ordered pair of objects. Needs one row per recipe, so call it once per wording.
    Read `accuracy` against `lazy_accuracy`, which searches with `star b` alone. If only the object matters, the lazy
    search already finds `star a` about one time in three, because only three captions of the star are left.
    """
    vectors = _as_vectors(vectors)
    objects, sides, table = _recipe_table(_as_ids(object_ids, len(vectors)), _as_ids(side_ids, len(vectors)))
    if side_a not in sides or side_b not in sides or side_a == side_b:
        raise ValueError(f"need two different sides out of {sides.tolist()}")
    if len(objects) < 2:
        raise ValueError("an analogy needs at least two objects")
    unit = _unit(vectors)
    a, b = table[:, np.searchsorted(sides, side_a)], table[:, np.searchsorted(sides, side_b)]
    ball, star = np.nonzero(~np.eye(len(objects), dtype=bool))
    rows = np.arange(len(ball))

    def accuracy(queries):
        scores = queries @ unit.T
        for used in (a[ball], b[ball], b[star]):
            scores[rows, used] = -np.inf
        return float(_wins(scores, a[star]).mean())

    return {
        # Inputs are made unit length first, so one long vector cannot dominate the sum.
        "accuracy": accuracy(_unit(unit[a[ball]] - unit[b[ball]] + unit[b[star]])),
        "lazy_accuracy": accuracy(unit[b[star]]),
        "questions": len(ball),
    }


def average_vector_score(train_vectors, test_vectors):
    """Measure 7: the score of a lazy student that always answers with the average training vector."""
    train, test = _as_vectors(train_vectors), _as_vectors(test_vectors)
    average = train.mean(axis=0)
    return {
        "cosine": float((_unit(test) @ _unit(average[None])[0]).mean()),
        "mean_squared_error": float(((test - average) ** 2).mean()),
    }
