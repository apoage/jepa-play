"""The ladder of ideas/06: every answer is checked by a second solver that reads only the question text."""
import copy
import itertools
import re
from collections import Counter, defaultdict

import numpy as np
import pytest

from jepa_play.cards.ladder import (CANNOT_TELL, WORDINGS_1, WORDINGS_2, WORDINGS_3, draw_picture, lazy_scores,
                                    make_ladder)
from jepa_play.cards.shapes import OBJECTS

SEEDS = (0, 1, 2)
SPLITS = {1: {"train", "test_wording"},
          2: {"train", "tune", "test_wording", "test_combination"},
          3: {"train", "tune", "test_wording", "test_combination", "test_longer"}}

# Written out again on purpose, not imported.
FACTS_TO_KNOW = dict(ping="pong", wish="star", kick="ball", finger="ring", love="heart", roof="house", forest="tree",
                     plus="cross", toadstool="mushroom", rain="umbrella", ding="bell", king="crown", climb="ladder",
                     sky="cloud", sand="hourglass", harbour="anchor", sail="boat", nail="hammer", night="lamp",
                     meow="cat", winter="snowman")


@pytest.fixture(scope="module", params=SEEDS)
def cards(request):
    return make_ladder(request.param)


@pytest.fixture(scope="module")
def scores(cards):
    return lazy_scores(cards)


# --- The second solver. It gives every object numbers and shares no code with the generator. ---

STEP = {"left": (0, -1), "right": (0, 1), "top": (1, -1), "above": (1, -1), "bottom": (1, 1), "below": (1, 1)}


def read(text):
    """Question text -> (set of (axis, smaller object, larger object), what is asked)."""
    told, asked = re.split(r"[.!] (?!.*[.!] )", text, maxsplit=1)
    tokens = [w for w in re.findall(r"[a-z]+", told) if w in OBJECTS or w in STEP]
    order = set()

    def add(a, word, b):  # a is <word> of b
        axis, sign = STEP[word]
        order.add((axis, a, b) if sign < 0 else (axis, b, a))

    if len(tokens) == 4:  # both objects with their own side
        if tokens[0] in STEP:
            tokens = [tokens[1], tokens[0], tokens[3], tokens[2]]
        add(tokens[0], tokens[1], tokens[2])
        add(tokens[2], tokens[3], tokens[0])
    else:
        assert len(tokens) % 3 == 0, text
        for i in range(0, len(tokens), 3):
            x, y, z = tokens[i:i + 3]
            if x in STEP:  # "left of the ball is the star"
                add(z, x, y)
            else:
                add(x, y, z)
    words = re.findall(r"[a-z]+", asked)
    objects, sides = [w for w in words if w in OBJECTS], [w for w in words if w in STEP]
    if len(objects) == 2:
        x = re.search(r"\bis the (\w+)", asked).group(1)
        y, = set(objects) - {x}
        return order, ("where", x, y)
    side, = [w for w in words if w in STEP]
    return order, ("what", STEP[side], objects[0] if objects else None)


def solve(text):
    order, ask = read(text)
    names = {name for _, a, b in order for name in (a, b)}
    if ask[0] == "where":
        # Try every arrangement of the objects that fits the facts and see which answers survive.
        seen = set()
        for line in itertools.permutations(sorted(names)):
            place = {name: i for i, name in enumerate(line)}
            if all(place[a] < place[b] for _, a, b in order):
                seen.add("left" if place[ask[1]] < place[ask[2]] else "right")
        assert seen, f"impossible facts: {text}"
        return seen.pop() if len(seen) == 1 else CANNOT_TELL
    (axis, sign), reference = ask[1], ask[2]
    fitting = [(a if sign < 0 else b, b if sign < 0 else a) for ax, a, b in order if ax == axis]
    found = {near for near, far in fitting if reference in (None, far)}
    assert len(found) == 1, text
    return found.pop()


def test_solver_by_hand():
    assert solve("the ball is left of the star. what is on the right?") == "star"
    assert solve("top: cat. bottom: bell. above the bell, there is which object?") == "cat"
    assert solve("the cat is left of the bell, the star is right of the bell. where is the cat from the star?") == "left"
    assert solve("the cat is left of the bell, the star is right of the bell. from the cat, where is the star?") == "right"
    assert solve("the cat is left of the bell, the star is left of the bell. where is the cat from the star?") == CANNOT_TELL
    assert solve("left of the bell is the cat. what is left of the bell?") == "cat"


def test_solver_agrees_with_every_answer(cards):
    checked = Counter()
    for card in cards:
        for text in card["questions"]:
            if card["level"] == 1:
                cue, = set(re.findall(r"[a-z]+", text)) & set(FACTS_TO_KNOW)
                assert FACTS_TO_KNOW[cue] == card["answer"]
            else:
                assert solve(text) == card["answer"], text
            checked[card["level"]] += 1
    assert min(checked[level] for level in (1, 2, 3)) >= 400


# --- Leaks ---

def text_key(card, text):
    """The recipe as read back from the text, so the check does not trust card["recipe"]."""
    if card["level"] == 1:
        cue, = set(re.findall(r"[a-z]+", text)) & set(FACTS_TO_KNOW)
        return 1, cue
    order, ask = read(text)
    if ask[0] == "where":  # "where is A from C" and "where is C from A" ask the same thing
        ask = ("where", *sorted(ask[1:]))
    return card["level"], frozenset(order), ask


def leaks(cards):
    splits = defaultdict(set)
    for card in cards:
        for text in card["questions"]:
            splits[text_key(card, text)].add(card["split"])
    return [key for key, found in splits.items() if len(found) > 1 and found != {"train", "test_wording"}]


def test_no_recipe_in_two_splits(cards):
    assert leaks(cards) == []
    # The same for the recipe field, and all wordings of a card tell one recipe.
    by_recipe = defaultdict(list)
    for card in cards:
        by_recipe[card["level"], card["recipe"]].append(card["split"])
        assert len({text_key(card, text) for text in card["questions"]}) == 1
    assert {tuple(sorted(found)) for found in by_recipe.values()} == {
        ("test_wording", "train"), ("tune",), ("test_combination",), ("test_longer",)}


def test_leak_check_finds_a_mirrored_copy():
    train = {"level": 3, "split": "train",
             "questions": ["cat left of bell, bell left of star. where is the cat from the star?"]}
    mirrored = {"level": 3, "split": "tune",
                "questions": ["star right of bell, bell right of cat. where is the star from the cat?"]}
    other = {"level": 3, "split": "tune",
             "questions": ["cat left of star, star left of bell. where is the cat from the bell?"]}
    assert len(leaks([train, mirrored])) == 1
    assert leaks([train, other]) == []


def test_facts_are_in_normal_form(cards):
    for card in cards:
        facts, _ = card["recipe"]
        assert list(facts) == sorted(facts)
        assert {side for _, side, _ in facts} <= {"left", "top"}


def test_wordings_do_not_leak(cards):
    for level in (1, 2, 3):
        used = defaultdict(set)
        texts = defaultdict(set)
        for card in cards:
            if card["level"] == level:
                kind = "new" if card["split"] == "test_wording" else "known"
                used[kind].update(card["wordings"])
                texts[kind].update(card["questions"])
                assert len(card["questions"]) == len(card["wordings"])
        assert len(used["known"]) == 14 and len(used["new"]) == 6
        assert not used["known"] & used["new"]
        assert not texts["known"] & texts["new"]


def test_wordings_differ_in_more_than_word_order(cards):
    # Otherwise a held-out wording would be known already to a model that ignores order.
    assert len(WORDINGS_1) == len(WORDINGS_2) == len(WORDINGS_3) == 20
    bags = defaultdict(list)
    for card in cards:
        if card["split"] in ("train", "test_wording"):
            for text in card["questions"]:
                words = [w for w in re.findall(r"[a-z]+", text) if w not in OBJECTS and w not in STEP]
                bags[card["level"], card["recipe"]].append(tuple(sorted(words)))
    for found in bags.values():
        assert len(found) == len(set(found)) == 20


def pairs_in(card):
    names = sorted({name for a, _, b in card["recipe"][0] for name in (a, b)})
    return {frozenset(pair) for pair in itertools.combinations(names, 2)}


def test_held_out_pairs_are_new_everywhere(cards):
    held = set().union(*(pairs_in(c) for c in cards if c["held_out"] == "pair"))
    assert len(held) == 40
    for card in cards:
        if card["held_out"] != "pair":
            assert not pairs_in(card) & held  # also not told in a level 3 chain
    tune = set().union(*(pairs_in(c) for c in cards if c["level"] == 2 and c["split"] == "tune"))
    train = set().union(*(pairs_in(c) for c in cards if c["level"] == 2 and c["split"] == "train"))
    assert not tune & train


def combinations_in(card):
    (a, side, b), = card["recipe"][0]
    return {(a, side), (b, {"left": "right", "top": "bottom"}[side])}


def test_held_out_combinations_are_new_at_level_2(cards):
    level_2 = [c for c in cards if c["level"] == 2]
    known = set().union(*(combinations_in(c) for c in level_2 if c["split"] == "train"))
    held = {(name, side) for name in OBJECTS for side in ("left", "right", "top", "bottom")} - known
    assert len(held) == len({name for name, _ in held}) == 8
    assert Counter(side for _, side in held) == dict(left=2, right=2, top=2, bottom=2)
    train_pairs = set().union(*(pairs_in(c) for c in level_2 if c["split"] == "train"))
    for card in level_2:
        assert bool(combinations_in(card) & held) == (card["held_out"] == "object_side")
        if card["held_out"] == "object_side":
            assert pairs_in(card) <= train_pairs  # only the combination is new


def test_whole_triples_are_held_out(cards):
    sets = defaultdict(set)
    for card in cards:
        if card["level"] == 3:
            names = frozenset(name for a, _, b in card["recipe"][0] for name in (a, b))
            assert len(names) == len(card["recipe"][0]) + 1
            sets[card["split"]].add(names)
    assert sets["train"] == sets["test_wording"]
    for a, b in itertools.combinations(("train", "tune", "test_combination"), 2):
        assert not sets[a] & sets[b]
        assert {len(names) for names in sets[a] | sets[b]} == {3}
    assert Counter(len(names) for names in sets["test_longer"]) == {4: 40, 5: 40}


# --- Lazy answers ---

def test_answers_are_balanced(cards, scores):
    for level, splits in SPLITS.items():
        for split in splits:
            assert scores[level, split]["commonest"] < scores[level, split]["chance"] + 0.03
    # The scores above use the commonest answer of train. Each split's own favourite must not pay either.
    for held_out, limit in (("", 0.08), ("pair", 0.08), ("object_side", 0.12)):
        answers = Counter(c["answer"] for c in cards if c["level"] == 2 and c["held_out"] == held_out)
        assert len(answers) == 20
        assert max(answers.values()) / answers.total() < limit
    per_set = defaultdict(Counter)
    for card in cards:
        if card["level"] == 3:
            names = frozenset(name for a, _, b in card["recipe"][0] for name in (a, b))
            per_set[card["split"], names][card["answer"]] += 1
    for answers in per_set.values():  # so the names of the objects say nothing about the answer
        assert answers == {"left": 2, "right": 2, CANNOT_TELL: 2}


def test_word_bag_does_not_solve_level_3(scores):
    for split in SPLITS[3]:
        assert scores[3, split]["word_bag"] < 0.40


def test_word_bag_lookup_does_not_solve_level_3_either(cards):
    # A table instead of a linear rule: (wording, how many "left", how many "right") -> commonest train answer.
    def rows(split):
        for card in cards:
            if card["level"] == 3 and card["split"] == split:
                for wording, text in zip(card["wordings"], card["questions"]):
                    words = re.findall(r"[a-z]+", text)
                    yield (wording, words.count("left"), words.count("right")), card["answer"]

    table = defaultdict(Counter)
    for key, answer in rows("train"):
        table[key][answer] += 1
    right = [table[key].most_common(1)[0][0] == answer for key, answer in rows("test_combination")]
    assert len(right) == 360 * 14
    assert np.mean(right) < 0.40


def test_both_directions_are_said_equally_often(cards):
    # Whatever the answer is, half of the facts are told with "left" and half with "right".
    for answer in ("left", "right", CANNOT_TELL):
        words = Counter(w for c in cards if c["level"] == 3 and c["answer"] == answer
                        for text in c["questions"] for w in re.findall(r"left|right", text))
        assert abs(words["left"] / words.total() - 0.5) < 0.03


def test_reading_one_fact_is_worth_two_thirds_at_level_3(cards):
    # Not a word bag: x's own fact gives left and right for free and fails only on "cannot tell".
    # A model has to beat this number, not 1/3, before it can be said to chain facts.
    for split in SPLITS[3]:
        right = []
        for card in cards:
            if card["level"] == 3 and card["split"] == split:
                facts, (_, x, _) = card["recipe"]
                (a, _, _), = [fact for fact in facts if x in (fact[0], fact[2])]
                right.append(("left" if a == x else "right") == card["answer"])
        assert np.mean(right) == pytest.approx(2 / 3)


def test_facts_are_told_in_changing_order(cards):
    # Within one card, sometimes x is named before y and sometimes after.
    changing = []
    for card in cards:
        if card["level"] == 3:
            _, x, y = card["recipe"][1]
            told = [re.findall(r"[a-z]+", text) for text in card["questions"]]
            changing.append(len({words.index(x) < words.index(y) for words in told}) == 2)
    assert np.mean(changing) > 0.95


def test_level_3_cannot_be_answered_without_the_facts(cards):
    # A model that skips the facts and remembers (objects, question) -> answer must stay at chance,
    # also on test_wording, which repeats the recipes of train.
    answers = defaultdict(Counter)
    for card in cards:
        if card["level"] == 3:
            names = frozenset(name for a, _, b in card["recipe"][0] for name in (a, b))
            answers[card["split"], names, card["recipe"][1]][card["answer"]] += 1
    for found in answers.values():
        assert set(found) == {"left", "right", CANNOT_TELL}
        assert len(set(found.values())) == 1


def test_lazy_scores_report_the_partial_readers(cards, scores):
    # Counted again here from the text: use only the facts that name x or y, and see if they agree.
    for split in SPLITS[3]:
        right = []
        for card in cards:
            if card["level"] == 3 and card["split"] == split:
                order, (_, x, y) = read(card["questions"][0])
                sides = {"left" if a == x or b == y else "right" for _, a, b in order if {x, y} & {a, b}}
                right.append((sides.pop() if len(sides) == 1 else CANNOT_TELL) == card["answer"])
        assert scores[3, split]["end_facts"] == pytest.approx(np.mean(right))
        assert scores[3, split]["one_fact"] == pytest.approx(2 / 3)
    assert scores[3, "test_combination"]["end_facts"] == 1  # a triple has no other facts
    assert 0.8 < scores[3, "test_longer"]["end_facts"] < 0.95  # so 85 % on longer chains is no proof of chaining


def test_word_bag_at_level_2_depends_on_the_question(cards):
    # "What is right of the ball?" with two objects has a shortcut: name the other one.
    # "What is on the right?" has not. New pairs only, so nothing can be remembered.
    for kind, low, high in (("of", 0.95, 1.0), ("on", 0.4, 0.7)):
        chosen = [c for c in cards if c["level"] == 2 and c["recipe"][1][0] == kind and c["held_out"] in ("", "pair")]
        assert low <= lazy_scores(chosen)[2, "test_combination"]["word_bag"] <= high


def test_word_bag_can_win():
    # The ruler must be able to report a shortcut: put the answer into the question.
    cards = copy.deepcopy([c for c in make_ladder(0) if c["level"] == 3])
    for card in cards:
        card["questions"] = [f"{text} hint {card['answer'].replace(' ', '')}hint" for text in card["questions"]]
    assert lazy_scores(cards)[3, "test_combination"]["word_bag"] > 0.99


def test_lazy_scores_need_train_cards(cards):
    with pytest.raises(ValueError):
        lazy_scores([c for c in cards if c["split"] == "tune"])


# --- Shape and pictures ---

def test_splits_and_fields(cards):
    for level, splits in SPLITS.items():
        assert {c["split"] for c in cards if c["level"] == level} == splits
    expected = {"train": {""}, "tune": {""}, "test_wording": {"wording"}, "test_longer": {"length"}}
    for card in cards:
        allowed = expected.get(card["split"]) or {2: {"pair", "object_side"}, 3: {"triple"}}[card["level"]]
        assert card["held_out"] in allowed
        for text in card["questions"]:
            assert "{" not in text and "  " not in text and text == text.lower()
        assert (card["question_picture"] is not None) == (card["level"] == 2)


def test_pictures_show_the_answer(cards):
    for card in cards:
        picture = card["answer_picture"]
        if card["level"] == 1:
            assert [shape[0] for shape in picture] == ["ball" if card["answer"] == "pong" else card["answer"]]
        elif card["level"] == 2:
            assert [shape[0] for shape in picture] == [card["answer"]]
            assert picture[0] in card["question_picture"]
            (name_a, xa, ya, _), (name_b, xb, yb, _) = card["question_picture"]
            order, _ = read(card["questions"][0])
            shown = {(0, name_a, name_b) if xa < xb else (0, name_b, name_a)} if xa != xb else \
                {(1, name_a, name_b) if ya < yb else (1, name_b, name_a)}
            assert shown == order
        elif card["answer"] == CANNOT_TELL:
            assert picture == ()
        else:
            place = {name: x for name, x, _, _ in picture}
            _, (_, x, y) = read(card["questions"][0])
            assert (place[x] < place[y]) == (card["answer"] == "left")


def test_draw_picture(cards):
    scene = next(c for c in cards if c["level"] == 2)
    both = draw_picture(scene["question_picture"], 32)
    alone = [draw_picture((shape,), 32) for shape in scene["question_picture"]]
    assert both.shape == (32, 32) and both.dtype == np.uint8
    assert all(picture.max() > 200 for picture in alone)
    assert np.array_equal(both, alone[0].astype(int) + alone[1])  # no overlap
    assert draw_picture((), 32).max() == 0


def test_seed(cards):
    assert make_ladder(4) == make_ladder(4) != make_ladder(5)
