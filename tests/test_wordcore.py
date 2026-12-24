"""Fixed word vectors in, the same space out, and objects that training never sees. CPU."""
import json
import re
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import new_objects as script
from jepa_play import core, wordcore

KEY = jax.random.key(0)
SMALL = core.Config(width=32, layers=2, heads=2, state=32, batch=(8, 24), steps=400, rate=3e-3, dropout=0.0, weight_decay=0.0,
                    thinking=2, outputs=20)
WORDS = script.names()


def some_vectors(n=60, d=20, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)) * np.linspace(1, 0.1, d) + 2 * np.eye(d)[0]
    return x / np.linalg.norm(x, axis=1, keepdims=True)


# --- the three tables ---


def test_random_vectors_have_the_same_mean_length_and_spectrum():
    teacher = some_vectors()
    drawn = wordcore.random_like(teacher, np.random.default_rng(1))
    np.testing.assert_allclose(np.linalg.norm(drawn, axis=1), 1)
    np.testing.assert_allclose(drawn.mean(0), teacher.mean(0), atol=1e-3)
    a, b = (np.linalg.eigvalsh(np.cov(x.T)) for x in (teacher, drawn))
    assert np.abs(a - b).max() < 0.1 * a.max()
    # Nothing of the teacher's word is left in the row of that word.
    centred = teacher - teacher.mean(0)
    own = [((wordcore.random_like(teacher, np.random.default_rng(i)) - teacher.mean(0)) * centred).sum(1).mean() for i in range(20)]
    assert abs(np.mean(own)) < 0.02 * centred.var(0).sum()
    assert np.abs(drawn - wordcore.random_like(teacher, np.random.default_rng(2))).max() > 0.1


def test_shuffled_moves_every_object_and_no_other_word():
    teacher = some_vectors(len(WORDS))
    table = script.arm_vectors("shuffled", WORDS, teacher, 0)
    rows = [WORDS.index(o) for o in script.OBJECTS]
    others = np.setdiff1d(np.arange(len(WORDS)), rows)
    assert (table[others] == teacher[others]).all()
    assert (np.abs(table[rows] - teacher[rows]).max(1) > 0).all()
    assert sorted(map(tuple, table[rows])) == sorted(map(tuple, teacher[rows]))


def test_scale_comes_from_training_words_only():
    vectors, known = some_vectors(), np.arange(40)
    changed = vectors.copy()
    changed[50] = 5
    np.testing.assert_array_equal(wordcore.word_inputs(vectors, known)[:42], wordcore.word_inputs(changed, known)[:42])
    np.testing.assert_array_equal(wordcore.answer_targets(vectors, known)[:40], wordcore.answer_targets(changed, known)[:40])
    assert (wordcore.word_inputs(vectors, known)[:2] == 0).all()
    assert abs((wordcore.answer_targets(vectors, known)[known] ** 2).mean() - 1) < 1e-5


def test_words_are_split_as_in_the_core():
    text = "left: star. right: ball. on the left, there is which object?"
    assert set(core.split_words(text)) <= set(WORDS)
    assert set(WORDS) == {w for s in script.SEEDS for c in script.make_ladder(s) if c["level"] > 1 for t in c["questions"]
                          for w in core.split_words(t)} | {"cannot tell"}


# --- what is held out ---


@pytest.mark.parametrize("seed", script.SEEDS)
def test_no_held_out_word_reaches_training_or_tune(seed):
    new, cells = script.held_out(seed), script.make_cards(seed)
    assert len(new) == 4
    for cell in ("train", "tune"):
        for card in cells[cell]:
            assert card["answer"] not in new
            assert not any(set(re.findall("[a-z]+", text)) & new for text in card["questions"])
    # The same again in the numbers that training really reads.
    data = script.training_data(cells["train"], WORDS, some_vectors(len(WORDS)))
    rows = [WORDS.index(o) for o in new]
    assert not np.isin(data["numbers"], np.array(rows) + wordcore.FIRST).any()
    used = np.concatenate([data["rows"][g][: data["count"][g]] for g in range(2)])
    assert len(used) == sum(len(c["questions"]) for c in cells["train"]) and not np.isin(data["answer_id"][used], rows).any()


def test_every_object_is_held_out_once():
    assert set().union(*map(script.held_out, script.SEEDS)) == set(script.OBJECTS)


@pytest.mark.parametrize("seed", script.SEEDS)
def test_cells_hold_what_they_say(seed):
    new, cells = script.held_out(seed), script.make_cards(seed)
    train = {text for c in cells["train"] for text in c["questions"]}
    for cell, cards in cells.items():
        for card in cards:
            count = len(script.objects_of(card) & new)
            assert count == (3 if cell == "3 | all new" else 2 if "both new" in cell else 1 if "one new" in cell else 0)
            assert cell in ("train", "tune") or not train & set(card["questions"])
            assert "answer" not in cell or (card["answer"] in new) == cell.endswith("answer new")
    main = cells[script.MAIN]
    sides = {}
    for card in main:
        sides.setdefault(card["recipe"][0], []).append(card["answer"])
    assert all(len(set(a)) == len(a) == 2 for a in sides.values())  # each scene asks for both, so a fixed choice gets 50 %
    answers = [c["answer"] for c in cells["3 | all new"]]
    assert [answers.count(a) for a in ("left", "right", "cannot tell")] == [24, 24, 24]


def test_objects_of_the_choice_are_not_those_of_the_test():
    cells = script.make_cards(0, also_held=script.held_out(1))
    hidden = script.held_out(0) | script.held_out(1)
    assert not any(script.objects_of(c) & hidden for cell in ("train", "tune") for c in cells[cell])
    assert all(script.objects_of(c) <= script.held_out(1) for c in cells["2 on | both tune objects"])


# --- the core ---


def test_same_start_as_the_core_apart_from_the_words():
    ours, theirs = wordcore.start(SMALL, KEY, 20)[0], core.start(SMALL, KEY)[0]
    assert ours.words.shape == (20, 32)

    def without(params):
        return eqx.tree_at(lambda p: p.words, params, None)

    for a, b in zip(jax.tree.leaves(without(ours)), jax.tree.leaves(without(theirs)), strict=True):
        np.testing.assert_array_equal(a, b)


def copy_task(known, d=20, n=60):
    """One-word texts, "lamp" -> lamp."""
    vectors = some_vectors(n, d)
    inputs, targets = wordcore.word_inputs(vectors, known), wordcore.answer_targets(vectors, known)
    numbers = np.zeros((n, 4), np.int32)
    numbers[:, 0] = np.arange(n) + wordcore.FIRST
    data = {"numbers": numbers, "answer_id": np.arange(n), "inputs": inputs, "targets": targets,
            "rows": np.resize(known, (2, n)), "count": np.array([len(known)] * 2)}
    return jax.tree.map(jnp.asarray, data)


@pytest.mark.parametrize("arm", ["mse", "infonce"])
def test_copying_reaches_words_never_trained(arm):
    config = replace(SMALL, arm=arm, steps=1500)
    data = copy_task(np.arange(50))
    params, state = wordcore.start(config, KEY, 20)

    def right(params):
        guess = core.run_core(wordcore.as_core(config, params, data["inputs"]), np.asarray(data["numbers"]), (2,))[1][2]
        targets = np.asarray(data["targets"])
        scores = guess @ (targets / np.linalg.norm(targets, axis=1, keepdims=True)).T
        return (scores.argmax(1) == np.arange(60))[50:].mean()

    before = right(params)
    params, _, losses = jax.jit(lambda p, s: wordcore.train_part(p, s, data, KEY, 0, config, config.steps))(params, state)
    assert losses[-1] < losses[0] and before <= 0.2 and right(params) >= 0.6  # chance 1/60


def test_only_the_map_is_trained_not_the_fixed_vectors():
    data = copy_task(np.arange(50))
    params, state = wordcore.start(SMALL, KEY, 20)
    after, _, _ = wordcore.train_part(params, state, data, KEY, 0, SMALL, 3)
    assert jax.tree.structure(params) == jax.tree.structure(after) and jnp.abs(after.words - params.words).max() > 0
    assert sum(x.size for x in jax.tree.leaves(params)) == sum(x.size for x in jax.tree.leaves(core.start(SMALL, KEY)[0])) \
        - core.WORD_SLOTS * 32 + 20 * 32


# --- reading the answers ---


def test_describe_tells_the_mistakes_apart():
    cells, new = script.make_cards(0), script.held_out(0)
    cards = cells[script.MAIN]
    card, place, texts, _, right = script.rows_of(cards, WORDS)
    targets = np.random.default_rng(0).normal(size=(len(WORDS), 20))

    def read(picked, guess):
        return script.describe(script.MAIN, cards, card, place, texts, picked, guess, right, WORDS, targets, new)

    perfect = read(right, targets[right])
    assert perfect["right"] == perfect["names one of the two"] == perfect["closer of the two"] == 1
    assert perfect["answer changes with the side"]["share"] == 1 and perfect["answer changes with the side"]["pairs of texts"] > 50
    favourite = np.array([WORDS.index(min(script.objects_of(cards[c]))) for c in card])
    one = read(favourite, targets[favourite])
    assert one["right"] == one["closer of the two"] == 0.5 and one["answer changes with the side"]["share"] == 0
    seen = np.full(len(right), WORDS.index(next(o for o in script.OBJECTS if o not in new)))
    assert read(seen, None)["kinds"] == {"a seen object not in the scene": 1.0}


def test_lookup_finds_the_same_text():
    cells = script.make_cards(0)
    few = {**{k: cells["train"][:40] for k in ("train",)}}["train"]
    data = script.training_data(few, WORDS, some_vectors(len(WORDS), 40))
    rows = script.rows_of(few, WORDS)
    found = script.lookups(rows, rows[3], data["inputs"])
    assert (found["in order"] == rows[4]).all()


def test_rules_can_pass_and_fail():
    good, coin = [0.9, 0.92, 0.95, 0.91, 0.9], [0.5, 0.52, 0.49, 0.5, 0.51]
    one = script.compare({"teacher": good, "random": coin, "shuffled": coin})
    assert one["rule 2, the teacher's meaning helps"] and one["rule 1, relations carry over to new objects"] == {
        "teacher": True, "random": False, "shuffled": False}
    one = script.compare({"teacher": good, "random": coin, "shuffled": good})
    assert not one["rule 2, the teacher's meaning helps"] and "set of vectors helps" in one["sentence"]
    for random in (good, [1.0] * 5):
        one = script.compare({"teacher": good, "random": random, "shuffled": coin})
        assert not one["rule 2, the teacher's meaning helps"] and "buys nothing" in one["sentence"]


def test_floor_changes_the_sentence_but_never_the_kill_rule():
    def all_arms(*values):
        return {arm: [v + 0.001 * i for i in range(5)] for arm, v in zip(script.ARMS, values)}

    zero, high = all_arms(0, 0, 0), all_arms(0.9, 0.9, 0.9)
    better = all_arms(0.8, 0.5, 0.5)
    better["random"] = [0.5, 0.52, 0.49, 0.5, 0.51]
    one = script.decide(zero, zero, better)
    assert one["floor"] and not one["kill rule passed"] and one["sentence"] == "the teacher's meaning helps"
    one = script.decide(zero, high, better)
    assert not one["floor"] and "buys nothing" in one["sentence"]
    assert script.decide(better, high, zero)["kill rule passed"]


def test_choice_of_the_loss():
    def tries(mse, infonce):
        return {(arm, loss): {"tune objects, 2 on": s[0], "tune objects, 2 on, closer of the two": 0.5, "tune, 3": s[1]} for loss, s in (("mse", mse), ("infonce", infonce))
                for arm in ("teacher", "random")}

    assert script.chosen_loss(tries((0.9, 0.1), (0.5, 1.0))) == "mse"
    assert script.chosen_loss(tries((0.90, 0.1), (0.89, 1.0))) == "infonce"


def test_the_chosen_loss_is_the_one_the_rule_gives():
    file = script.OUT / "choice.jsonl"
    if not file.exists():
        pytest.skip("the tries are not on this machine")
    tries = [json.loads(line) for line in file.read_text().splitlines()]
    assert script.LOSS == script.chosen_loss({(one["arm"], one["loss"]): one["log"][-1] for one in tries})
