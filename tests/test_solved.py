"""The solved toddler on made-up data. No teacher needed."""
import numpy as np
import pytest

from experiments import solved_toddler as script
from jepa_play import solved
from jepa_play.cards.ladder import make_ladder

ANSWERS, DIM = 8, 40


def made_up(linear, seed, cards=400, wordings=4):
    """Train, tune and test rows. The teacher's question vector is a random rotation of a hidden code plus noise.

    linear=True: the answer is the largest of the first ANSWERS numbers of the code, and those are nearly one-hot.
    linear=False: the answer is drawn at random, so nothing can predict it.
    """
    rng = np.random.default_rng(seed)
    answer_vectors = rng.normal(size=(ANSWERS, DIM))
    answer = np.tile(np.arange(ANSWERS), cards // ANSWERS)
    code = 0.3 * rng.normal(size=(cards, 20))
    code[np.arange(cards), answer] += 3
    if not linear:
        answer = rng.permutation(answer)
    teacher = code @ rng.normal(size=(20, DIM))
    features = code @ rng.normal(size=(20, 30))
    card = np.repeat(np.arange(cards), wordings)
    rows = {
        "teacher": teacher[card] + 0.1 * rng.normal(size=(len(card), DIM)),
        "features": features[card] + 0.1 * rng.normal(size=(len(card), 30)),
        "card": card, "level": np.ones(len(card), int), "answer": answer_vectors[answer[card]], "answer_id": answer[card],
    }
    parts = [card < cards * 0.6, (card >= cards * 0.6) & (card < cards * 0.8), card >= cards * 0.8]
    return [{key: value[part] for key, value in rows.items()} for part in parts], answer_vectors


def scores(train, tune, test, answer_vectors, k=16):
    model = solved.fit(train, tune, sizes=(k,))[k]
    mean = model["predictor"]["mean_y"]
    result = []
    for coordinates in (solved.encode_teacher(model, test["teacher"]), solved.encode_cheap(model, test["features"])):
        picked = solved.choose(solved.predict(model, coordinates), answer_vectors, mean)
        result.append((picked == test["answer_id"]).mean())
    return result


def test_recovers_a_true_linear_map():
    parts, answer_vectors = made_up(True, 0)
    step, toddler = scores(*parts, answer_vectors, k=20)
    assert step > 0.98 and toddler > 0.98


def test_ridge_finds_the_exact_map():
    rng = np.random.default_rng(1)
    x, slope = rng.normal(size=(200, 6)), rng.normal(size=(6, 3))
    found = solved.ridge(solved.moments(x, x @ slope + 5, np.ones(200)), 1e-12)
    np.testing.assert_allclose(found["slope"], slope, atol=1e-8)
    np.testing.assert_allclose(solved.apply(found, x), x @ slope + 5, atol=1e-8)


def test_chance_when_there_is_no_map():
    results = np.array([scores(*parts, vectors) for parts, vectors in (made_up(False, seed) for seed in range(20))])
    np.testing.assert_allclose(results.mean(0), 1 / ANSWERS, atol=0.04)


def test_fit_does_not_move_when_test_rows_change():
    """Through one table with split names, as the experiment does it: only the rows of train and tune reach `fit`."""
    parts, _ = made_up(True, 2)
    split = np.repeat(["train", "tune", "test"], [len(part["card"]) for part in parts])
    table = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}

    def fitted(table):
        return solved.fit(*({k: v[split == name] for k, v in table.items()} for name in ("train", "tune")), sizes=(8,))[8]

    def numbers(model):
        return np.concatenate([np.ravel(v) for part in (model, model["encoder"], model["predictor"])
                               for v in part.values() if not isinstance(v, dict)])

    before = numbers(fitted(table))
    changed = {key: value.copy() for key, value in table.items()}
    for key in ("teacher", "features", "answer"):
        changed[key][split == "test"] = 1e6
    np.testing.assert_array_equal(numbers(fitted(changed)), before)
    changed["teacher"][split == "train"] += np.eye(DIM)[0] * np.arange((split == "train").sum())[:, None]
    assert (numbers(fitted(changed)) != before).any()  # the check itself can fail


def test_vocabulary_comes_from_the_texts_given():
    vocabulary = solved.make_vocabulary(["star left"] * 3, least_texts=2)
    assert vocabulary == [("left",), ("star",), ("star", "left")]
    np.testing.assert_array_equal(solved.cheap_features(["left star", "ball"], vocabulary), [[1, 1, 0], [0, 0, 0]])


def test_word_pairs_tell_a_statement_from_its_reverse():
    texts = ["the star is left of the ball", "the ball is left of the star"]
    vocabulary = solved.make_vocabulary(texts, least_texts=1)
    one, other = solved.cheap_features(texts, vocabulary)
    assert (one != other).any()
    words = [i for i, token in enumerate(vocabulary) if len(token) == 1]
    np.testing.assert_array_equal(one[words], other[words])


def test_levels_weigh_the_same():
    weights = solved.equal_levels(np.array([1, 2, 2, 2, 3, 3]))
    np.testing.assert_allclose(weights, [1 / 3, 1 / 9, 1 / 9, 1 / 9, 1 / 6, 1 / 6])


def test_a_tie_is_no_answer():
    candidates = np.array([[1.0, 0], [0, 1.0], [-1.0, 0]])
    picked = solved.choose(np.array([[2.0, 0.1], [1.0, 1.0], [0, 0]]), candidates, np.zeros(2))
    assert picked.tolist() == [0, -1, -1]


def test_save_and_load(tmp_path):
    parts, _ = made_up(True, 3)
    model = solved.fit(parts[0], parts[1], sizes=(8,))[8]
    vocabulary = [("star",), ("star", "left")]
    solved.save_model(tmp_path / "model.npz", model, vocabulary)
    loaded, words = solved.load_model(tmp_path / "model.npz")
    assert words == vocabulary
    x = parts[2]["features"]
    np.testing.assert_array_equal(
        solved.predict(loaded, solved.encode_cheap(loaded, x)), solved.predict(model, solved.encode_cheap(model, x))
    )


# --- the fit against a second, plain numpy version of it ---


def noisy_rows(seed):
    """Two levels of unequal size, few cards and much noise, so that penalties, weights and averaging all matter."""
    rng = np.random.default_rng(seed)
    turn, mix, answer_map = rng.normal(size=(6, 10)), rng.normal(size=(6, 14)), rng.normal(size=(6, 5))

    def rows(cards, first_card, wordings):
        code = rng.normal(size=(len(cards), 6)) * [3, 2, 1, 1, 0.5, 0.5]
        code[cards == 2] += 1
        row = np.repeat(np.arange(len(cards)), wordings)
        return {
            "teacher": (code @ turn)[row] + 2 * rng.normal(size=(len(row), 10)) + 3,
            "features": (code @ mix)[row] + 3 * rng.normal(size=(len(row), 14)),
            "card": row + first_card, "level": cards[row],
            "answer": ((code @ answer_map) * np.where(cards == 2, -1, 1)[:, None] + 2 * rng.normal(size=(len(cards), 5)))[row],
        }

    return rows(np.repeat([1, 2], [6, 30]), 0, 3), rows(np.repeat([1, 2], [5, 12]), 100, 2)


def plain_fit(train, tune, k):
    """The same recipe written again with loops. Returns predictions for the tune rows and the two penalties."""
    def weights(levels):
        w = np.array([1 / np.sum(levels == one) for one in levels])
        return w / w.sum()

    def solve(x, y, w, penalty):
        mean_x, mean_y = w @ x, w @ y
        x, y = x - mean_x, y - mean_y
        xx = (x * w[:, None]).T @ x
        slope = np.linalg.solve(xx + penalty * np.trace(xx) * np.eye(len(xx)), (x * w[:, None]).T @ y)
        return lambda new: (new - mean_x) @ slope + mean_y

    def best(x, y, w, tune_x, tune_y):
        tried = [solve(x, y, w, penalty) for penalty in solved.PENALTIES]
        errors = [np.sum(weights(tune["level"]) @ (one(tune_x) - tune_y) ** 2) for one in tried]
        return tried[int(np.argmin(errors))], solved.PENALTIES[int(np.argmin(errors))]

    cards = np.unique(train["card"])
    question = np.stack([train["teacher"][train["card"] == c].mean(0) for c in cards])
    level = np.array([train["level"][train["card"] == c][0] for c in cards])
    answer = np.stack([train["answer"][train["card"] == c][0] for c in cards])
    w = weights(level)
    centre = w @ question
    turn = np.linalg.svd((question - centre) * np.sqrt(w)[:, None], full_matrices=False)[2][:k].T
    average = {c: question[i] for i, c in enumerate(cards)}
    average.update({c: tune["teacher"][tune["card"] == c].mean(0) for c in np.unique(tune["card"])})
    target = [np.stack([(average[c] - centre) @ turn for c in rows["card"]]) for rows in (train, tune)]
    encoder, encoder_penalty = best(train["features"], target[0], weights(train["level"]), tune["features"], target[1])
    predictor, predictor_penalty = best((question - centre) @ turn, answer, w, (tune["teacher"] - centre) @ turn, tune["answer"])
    ways = predictor((tune["teacher"] - centre) @ turn), predictor(encoder(tune["features"]))
    return ways, encoder_penalty, predictor_penalty


@pytest.mark.parametrize("seed", range(3))
def test_fit_agrees_with_a_plain_version(seed):
    train, tune = noisy_rows(seed)
    model = solved.fit(train, tune, sizes=(4,))[4]
    (step, toddler), encoder_penalty, predictor_penalty = plain_fit(train, tune, 4)
    assert min(solved.PENALTIES) < encoder_penalty and min(solved.PENALTIES) < predictor_penalty  # the choice matters
    assert (model["encoder_penalty"], model["predictor_penalty"]) == (encoder_penalty, predictor_penalty)
    np.testing.assert_allclose(solved.predict(model, solved.encode_teacher(model, tune["teacher"])), step, atol=1e-8)
    np.testing.assert_allclose(solved.predict(model, solved.encode_cheap(model, tune["features"])), toddler, atol=1e-8)


def test_choose_subtracts_the_average():
    """Far from zero all candidates point the same way. Without the subtraction a cautious guess gets the most average one."""
    mean = np.array([10.0, 10.0])
    candidates = mean + np.array([[4.0, 0], [0, 4.0], [-1.0, -1.2]])
    assert solved.choose(mean + np.array([[0.1, 0.01], [0.01, 0.1]]), candidates, mean).tolist() == [0, 1]


# --- the script: which rows it hands to the fit, and its rules ---


def test_table_keeps_test_rows_out():
    cards = make_ladder(0)
    names = {text for card in cards for text in [*card["questions"], card["answer"]]}
    table = script.make_table(cards, dict.fromkeys(names, np.ones(2)))
    row = 0
    for card in cards:
        known = len(card["questions"])
        for wording in range(known):
            aside = card["level"] == 1 and card["split"] == "train" and wording >= known - script.TUNE_WORDINGS_1
            assert table["train"][row] == (card["split"] == "train" and not aside)
            assert table["tune"][row] == (card["split"] == "tune" or aside)
            assert table["texts"][row] == card["questions"][wording]
            assert table["answers"][table["answer_id"][row]] == card["answer"]
            row += 1
    assert row == len(table["texts"])


def small_run(teacher_knows, noise_on_test=False):
    """`measure` on level 1 with a made-up teacher of 48 numbers."""
    cards = [card for card in make_ladder(0) if card["level"] == 1]
    rng, other = np.random.default_rng(0), np.random.default_rng(1)  # `other` leaves the train vectors as they were
    answers = {name: rng.normal(size=48) for name in sorted({card["answer"] for card in cards})}
    vectors = dict(answers)
    for card in cards:
        for text in card["questions"]:
            vectors[text] = 0.2 * rng.normal(size=48) + (answers[card["answer"]][::-1] if teacher_knows else 0)
            if noise_on_test and card["split"] != "train":
                vectors[text] = 100 * other.normal(size=48)
    return script.measure(cards, vectors, 0, shuffles=2)


def test_real_path_can_pass_and_fail():
    """A teacher of pure noise must fail through `step`, though `toddler` can still learn its vectors."""
    good, bad = small_run(True)[0], small_run(False)[0]
    assert script.kill_rule([good])["seeds passed"] == {"step": 1, "toddler": 1}
    assert script.kill_rule([bad])["seeds passed"]["step"] == 0
    assert not script.kill_rule([bad])["passed"]


def test_real_path_does_not_learn_from_test_rows():
    one, other = small_run(True)[1][64], small_run(True, noise_on_test=True)[1][64]
    for part in ("encoder", "predictor"):
        for key in one[part]:
            np.testing.assert_array_equal(one[part][key], other[part][key])
    np.testing.assert_array_equal(one["directions"], other["directions"])


def test_kill_rule_needs_four_of_five_seeds():
    good, bad = small_run(True)[0], small_run(False)[0]
    assert script.kill_rule([good] * 4 + [bad])["passed"]
    assert not script.kill_rule([good] * 3 + [bad] * 2)["passed"]


def test_favourite_and_change_tell_a_constant_from_a_reader():
    pairs, scenes, sides = np.array(["ab"] * 4), [0, 0, 1, 1], ["left", "right", "left", "right"]
    constant, reader = np.array([7, 7, 7, 7]), np.array([7, 8, 8, 7])
    assert script.favourite_share(pairs, constant) == 1 and script.answer_changes(scenes, sides, constant) == 0
    assert script.favourite_share(pairs, reader) == 0.5 and script.answer_changes(scenes, sides, reader) == 1
