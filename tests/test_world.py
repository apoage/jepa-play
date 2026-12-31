"""The world corpus of M4 after the M4R rework: the generator, the split plan, the format, the leakage checker
and the controls. One test per numbered change of the brief, each of which fails without that change."""
import copy
import itertools
import json
import re

import numpy as np
import pytest

from jepa_play import corpus as corpus_module
from jepa_play import controls, world as W
from experiments import build_world

SEEDS = (0, 1, 2)
K = build_world.K
HELD = set(W.LEVEL_2_FORMS)  # a level 2 form id is below len(TEMPLATES_2)


@pytest.fixture(scope="module", params=SEEDS)
def world(request):
    return W.World(request.param, "small")


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("world") / "small"
    build_world.build(root, "small", 0, picture_size=32)
    return corpus_module.load(str(root), with_vectors=False)


# --- the generator ---

def test_same_seed_same_items_other_seed_other_items(world):
    again = W.World(world.seed, "small")
    assert [i["question"] for i in again.items("dev")] == [i["question"] for i in world.items("dev")]
    assert [i["question"] for i in world.items("train")] == [i["question"] for i in again.items("train")]
    if world.seed != 1:
        other = W.World(1, "small")
        assert other.plan["forms"] != world.plan["forms"] or other.plan["pairs"] != world.plan["pairs"]
        assert [i["question"] for i in other.items("dev")] != [i["question"] for i in world.items("dev")]


def test_solver_by_hand():
    NT = W.CANNOT_TELL
    f = W.normal_form
    assert W.solve(((("ball", "left", "star"),), ("on", "right"))) == "star"
    assert W.solve(((("cat", "top", "bell"),), ("of", "top", "bell"))) == "cat"
    assert W.solve(((("cat", "left", "bell"), ("star", "right", "bell")), ("where", "cat", "star"))) == "left"
    assert W.solve(((("cat", "left", "bell"), ("star", "left", "bell")), ("where", "cat", "star"))) == NT
    assert W.solve(((("cat", "left", "bell"), ("bell", "left", "star")), ("where", "cat", "star"))) == "left"
    assert W.solve(((("cat", "left", "bell"), ("bell", "left", "star")), ("where", "star", "cat"))) == "right"
    assert W.solve(((("cat", "left", "bell"),), ("where", "cat", "star"))) == NT  # star is never placed
    assert W.solve(((("cat", "left", "bell"), ("cat", "right", "bell")), ("where", "cat", "bell"))) == NT
    assert W.solve((f([("cat", "left", "bell"), ("star", "top", "bell")]), ("where", "cat", "star"))) == NT


def test_every_answer_agrees_with_the_solver(world):
    for split in W.SPLITS:
        for item in world.items(split):
            assert item["answer"] == W.solve(item["recipe"]), item["question"]
            if item["label_kind"] != W.ANSWERABLE:
                assert item["answer"] == W.CANNOT_TELL


def test_text_is_well_formed(world):
    for split in W.SPLITS:
        for item in world.items(split):
            text = item["question"]
            assert "{" not in text and "  " not in text and text == text.lower() and text.endswith("?"), text
            assert set(item["objects"]) <= set(W.OBJECTS)
            assert item["answer"] in (*W.SIDES, *W.OBJECTS, W.CANNOT_TELL)


def test_facts_are_in_normal_form(world):
    for split in W.SPLITS:
        for item in world.items(split):
            facts = item["recipe"][0]
            assert list(facts) == sorted(facts)
            assert {side for _, side, _ in facts} <= {"left", "top"}


def test_question_texts_do_not_repeat_within_a_split(world):
    for split in W.SPLITS:
        texts = [item["question"] for item in world.items(split) if item["input_kind"] == 0]
        assert len(set(texts)) == len(texts)


def test_picture_items_are_unique_by_recipe_within_a_split(world):
    for split in W.SPLITS:
        if split == "train":
            continue  # train repeats a picture recipe with a new jitter
        keys = [world.recipe_key(i["recipe"]) for i in world.items(split) if i["input_kind"] == 1]
        assert len(set(keys)) == len(keys), split


def test_chain_lengths_per_split(world):
    for split in W.SPLITS:
        lengths = {item["length"] for item in world.items(split)}
        if split == "eval_longer_chains":
            assert lengths == {3, 4}
        elif split in ("eval_new_pair", "eval_new_object", "eval_pictures"):
            assert lengths == {1}
        elif split in ("eval_new_triple", "eval_transfer", "eval_missing"):
            assert lengths <= {1, 2}
        else:
            assert lengths == {1, 2}


def test_chain_id_and_level_2_id_round_trip(world):
    rng = np.random.default_rng(0)
    pools = world._pools()
    for rid in sorted(pools["level_2_dev"])[:50] + sorted(pools["level_2_eval"])[:50]:
        item = world._from_level_2_id("eval_known", rng, rid, W.LEVEL_2_FORMS[:1])
        assert world.level_2_recipe_id(item["recipe"]) == rid
    for rid in sorted(pools["chain_dev"])[:50] + sorted(pools["chain_eval"])[:50]:
        item = world._from_chain_id("eval_known", rng, rid, W.CHAIN_FORMS[:1])
        assert item["chain_id"] == rid


def test_labels_per_split(world):
    for split in W.SPLITS:
        labels = {item["label_kind"] for item in world.items(split)}
        if split == "eval_missing":
            assert labels == {W.MISSING, W.CONTRADICTION}
        elif split in ("train", "dev"):
            assert labels == {W.ANSWERABLE, W.MISSING, W.CONTRADICTION}
        else:
            assert labels == {W.ANSWERABLE}


# --- change 1: both orientations, and the name-order control at chance ---

def test_change_1_level_2_recipes_hold_both_orientations():
    """Sixteen asks per pair: eight put the name-sorted first object on the left or top, eight the other way."""
    for pair in (("ball", "star"), ("star", "ball"), (W.OBJECTS[3], W.OBJECTS[7])):
        recipes = W.World._level_2_recipes(pair)
        assert len(recipes) == W.World.N_LEVEL_2_ASKS == 16
        orientations = [W.World.orientation_of(r) for r in recipes]
        assert orientations == [0] * 8 + [1] * 8
        first, second = sorted(pair)
        for orientation, (facts, ask) in zip(orientations, recipes):
            (a, side, b), = facts
            assert (a == first) == (orientation == 0)  # a fact (a, left|top, b) has a on the left or top
            assert W.solve((facts, ask)) in (*W.OBJECTS, *W.SIDES)  # every ask is answerable


def test_change_1_both_orientations_in_every_split_with_level_2_items(world):
    """With one orientation, train was 1694/1694 and dev 194/194 (M4R). Now both are near a half everywhere."""
    for split in W.SPLITS:
        level_2 = [i for i in world.items(split) if i["length"] == 1 and i["label_kind"] == W.ANSWERABLE]
        if not level_2:
            continue
        share = sum(W.World.orientation_of(i["recipe"]) for i in level_2) / len(level_2)
        assert 0.3 <= share <= 0.7, (split, share)


def test_change_1_name_order_reader_is_at_chance_on_every_level_2_split(corpus):
    """The reader of the asked side and the names' order, ignoring the facts (M4R: 100 % before). It answers a
    binary guess on every level 2 item, so chance is one half; near chance on every split with level 2 items."""
    lazy = controls.lazy_scores(corpus)
    for name, scores in lazy.items():
        if "name_order" in scores:
            assert 0.35 <= scores["name_order"] <= 0.65, (name, scores["name_order"])


def test_change_1_name_order_reader_would_score_one_on_one_orientation(corpus):
    """The test can fail: on a corpus where every level 2 fact puts the first object on the left, the reader
    scores 1.0. So the near-chance assertion above is not vacuous."""
    import dataclasses
    split = corpus.split("eval_new_pair")
    planted = dataclasses.replace(split, texts=_one_orientation_texts(corpus, split))
    flipped = dataclasses.replace(corpus, splits={**corpus.splits, "eval_new_pair": planted})
    # the swapped names change the scene, not the stored answer: score the reader against the planted answers
    objects = set(corpus.meta["objects"])
    for text in planted.texts:
        order, ask = corpus_module.read_question(text, objects)
        assert controls.name_order_answer(order, ask) == controls.solve_text(order, ask), text


def _one_orientation_texts(corpus, split):
    """Rewrite every level 2 text so that the name-sorted first object is on the left or top, whatever the
    facts said: the generator's one-orientation defect, planted by hand."""
    objects = set(corpus.meta["objects"])
    out = []
    for row in range(len(split)):
        text = split.texts[row]
        order, ask = corpus_module.read_question(text, objects)
        (axis, a, b), = order
        first, second = sorted((a, b))
        if a != first:  # the second object is the smaller: swap the two names everywhere
            text = text.replace(a, "@@").replace(b, a).replace("@@", b)
        out.append(text)
    return out


# --- change 2: every object name in the vocabulary ---

def test_change_2_every_object_name_is_in_the_vocabulary_and_no_name_is_unk(corpus):
    """All thirty names, so a held-out object is never the unk token (the M1 core zeroes an unknown word)."""
    names = set(corpus.meta["objects"])
    assert len(names) == 30 and names <= set(corpus.vocab)
    unk = corpus.meta["tokens"].index("<unk>")
    for name in ("eval_new_object", "eval_transfer"):
        split = corpus.split(name)
        held = set(corpus.meta["plan"]["objects_held_out"])
        for row in range(len(split)):
            for o in split.objects[row]:
                if int(o) in held:
                    word = corpus.meta["objects"][int(o)]
                    token = corpus.vocab.index(word)
                    assert token != unk and (split.tokens[row] == token).sum() >= 1, (name, word)


def test_change_2_eval_new_object_scores_only_where_the_answer_is_the_known_object(corpus):
    """A new name cannot be mapped to its answer vector by a core that never saw it. The split's scoring rule, used
    by the controls too: keep the items whose answer is a training object."""
    rows = corpus_module.scored_rows(corpus, "eval_new_object")
    split = corpus.split("eval_new_object")
    held = set(corpus.meta["plan"]["objects_held_out"])
    assert 0 < len(rows) < len(split)
    for row in rows:
        answer = corpus.answers[int(split.answer_id[row])]
        assert answer in W.SIDES or W.OBJECTS.index(answer) < W.OLD_COUNT  # the answer was trained
        assert any(int(o) in held for o in split.objects[row] if o >= 0)  # and a new object is in the scene
    cells = controls.cell_scores(corpus, "eval_new_object")
    assert cells["answer_object"]["n"] + cells["answer_side"]["n"] == len(rows)
    # the only familiar name is every scorable object answer: that cell cannot be won, the side cell can
    assert cells["answer_object"]["known_object"] == 1.0 and cells["answer_object"]["bar"] == 1.0
    assert cells["ask_where"]["bar"] < 0.9


# --- change 3: picture inputs in train and dev, apart from eval_pictures ---

def test_change_3_train_and_dev_hold_picture_inputs(world):
    """Before, train held no picture input, so the picture path was never trained (M4R). Now a share of the
    answerable items of train and dev is a picture, and the pictures of the three splits are apart."""
    for split, share in (("train", 0.15), ("dev", 0.15)):
        items = world.items(split)
        answerable = [i for i in items if i["label_kind"] == W.ANSWERABLE]
        pictures = [i for i in answerable if i["input_kind"] == 1]
        assert 0.08 <= len(pictures) / len(answerable) <= share + 0.05, (split, len(pictures), len(answerable))
    keys = {split: {world.recipe_key(i["recipe"]) for i in world.items(split) if i["input_kind"] == 1}
            for split in ("train", "dev", "eval_pictures")}
    assert not keys["train"] & keys["eval_pictures"] and not keys["dev"] & keys["eval_pictures"] and not keys["train"] & keys["dev"]


def test_change_3_training_pictures_have_placement_jitter(world):
    """Two draws of one recipe as a picture differ in placement: the jitter is on the training path."""
    recipe = W.World._level_2_recipes(("ball", "star"))[0]
    rng = np.random.default_rng(0)
    pictures = {tuple(W.scene_picture(recipe, rng)) for _ in range(20)}
    assert len(pictures) > 5  # not one fixed pattern
    assert W.scene_picture(recipe) == W.scene_picture(recipe)  # and the bare scene is fixed


def test_change_3_eval_pictures_asks_the_side_too(world):
    """G5 needs a side answer from a picture. "what is on the left?" answers an object; "where is a from b?" a side."""
    for split in ("train", "dev", "eval_pictures"):
        pictures = [i for i in world.items(split) if i["input_kind"] == 1]
        side = [i for i in pictures if i["recipe"][1][0] == "where"]
        assert 0.1 < len(side) / len(pictures) < 0.6, split
        assert {i["answer"] for i in side} == set(W.SIDES)
        assert {i["recipe"][1][0] for i in pictures} == {"on", "of", "where"}


def test_change_3_checker_catches_a_picture_recipe_in_two_splits(corpus, tmp_path):
    import shutil
    root = tmp_path / "planted"
    shutil.copytree(corpus.root, root)
    with np.load(root / "dev.npz", allow_pickle=False) as saved:
        arrays = {k: saved[k] for k in saved.files}
    questions = json.loads((corpus.root / "questions.json").read_text())
    # plant: copy eval_pictures row 0 (caption, objects, orientation, answer) into dev row 0
    pictures = corpus.split("eval_pictures")
    row = int(np.flatnonzero(pictures.input_kind == 1)[0])
    arrays["tokens"][0] = pictures.tokens[row]
    arrays["answer_id"][0] = pictures.answer_id[row]
    arrays["input_kind"][0] = 1
    arrays["picture_orientation"][0] = pictures.picture_orientation[row]
    arrays["objects"][0] = pictures.objects[row]
    arrays["label_kind"][0] = 0
    questions["dev"][0] = pictures.texts[row]
    np.savez(root / "dev.npz", **arrays)
    (root / "questions.json").write_text(json.dumps(questions))
    with pytest.raises(corpus_module.LeakageError, match="pictures: .* in both dev and eval_pictures"):
        corpus_module.check_leakage(corpus_module.load(root, with_vectors=False))


# --- change 4: no label phrases; the fact count alone does not mean "cannot tell" ---

def test_change_4_no_label_phrase_anywhere(world):
    """M4R: "that is all i know" and "but also" gave the label away. They appear nowhere now."""
    for split in W.SPLITS:
        for item in world.items(split):
            assert "that is all i know" not in item["question"] and "but also" not in item["question"], item["question"]


def test_change_4_a_phrase_rule_is_at_chance_and_a_fact_count_rule_scores_low(world):
    """Among one-fact "where" questions, "one fact, so cannot tell" is right about half the time: in train, and in
    dev in training forms and in held-out forms alike, so the form does not give it away either."""
    held = set(world.plan["forms"][3]["held_out"])
    train = [i for i in world.items("train") if i["input_kind"] == 0 and i["length"] == 1 and i["recipe"][1][0] == "where"]
    dev = [i for i in world.items("dev") if i["input_kind"] == 0 and i["length"] == 1 and i["recipe"][1][0] == "where"]
    for name, items in (("train", train), ("dev train forms", [i for i in dev if i["form"] not in held]),
                        ("dev held-out forms", [i for i in dev if i["form"] in held])):
        share = sum(i["label_kind"] == W.MISSING for i in items) / len(items)
        assert 0.25 <= share <= 0.75, (name, share, len(items))


def test_change_4_train_holds_answerable_one_fact_where_items(world):
    """The label is the solver's word, and one fact can still answer a "where": the fact count is no label."""
    train = world.items("train")
    one_where = [i for i in train if i["length"] == 1 and i["recipe"][1][0] == "where" and i["label_kind"] == W.ANSWERABLE]
    assert len(one_where) > 100
    assert all(W.solve(i["recipe"]) in W.SIDES for i in one_where)


# --- change 5: the bar ---

def test_change_5_the_bar_is_never_the_script_solver_nor_end_facts_on_two_facts(corpus):
    """end_facts is the task itself on two facts: on eval_new_triple it scores 1.0 and the bar stays below."""
    lazy = controls.lazy_scores(corpus)
    for name in ("eval_new_triple", "eval_known", "eval_transfer"):
        assert lazy[name]["end_facts"] == 1.0 or name == "eval_known"
        assert controls.bars(corpus)[name][0] < 0.9, (name, controls.bars(corpus)[name])
    assert controls.bars(corpus)["eval_longer_chains"][0] >= lazy["eval_longer_chains"]["end_facts"]  # kept there


def test_every_eval_split_but_missing_can_be_won(corpus):
    """The goal of the rework: a core that recomposes (the script solver scores 1.0) can get above the bar."""
    for name, (bar, _) in controls.bars(corpus).items():
        if name != "eval_missing":
            assert bar < 0.95, (name, bar)


def test_change_3_full_train_holds_the_planned_picture_share():
    items = W.World(0, "full").items("train")
    answerable = [i for i in items if i["label_kind"] == W.ANSWERABLE]
    share = sum(i["input_kind"] for i in answerable) / len(answerable)
    assert 0.12 <= share <= 0.18, share


def test_change_5_the_bar_is_at_least_every_allowed_reader(corpus):
    lazy = controls.lazy_scores(corpus)
    for name, scores in lazy.items():
        if name == "eval_missing":
            continue
        for reader in ("chance", "commonest", "word_bag", "always_abstain"):
            assert controls.bars(corpus)[name][0] >= scores[reader] - 1e-9, (name, reader)


def test_change_5_the_bar_includes_other_object_and_prints_always_abstain_on_eval_missing(corpus):
    lazy = controls.lazy_scores(corpus)
    assert "other_object" in lazy["eval_pictures"] and "other_object" in lazy["train"]
    assert lazy["eval_missing"]["always_abstain"] == 1.0  # printed, so a model is counted only above it
    assert controls.bars(corpus)["eval_missing"] == (1.0, "always_abstain")


def test_change_5_other_object_reader_scores_about_three_quarters_on_a_level_2_split(corpus):
    """"of" is always right, "on" half the time by a coin: about 0.75, and the split's bar is at least that."""
    lazy = controls.lazy_scores(corpus)
    cells = controls.cell_scores(corpus, "eval_new_pair")
    assert cells["ask_of"]["other_object"] == 1.0 and cells["ask_on"]["other_object"] == 0.5
    assert 0.68 <= lazy["eval_new_pair"]["other_object"] <= 0.82
    assert controls.bars(corpus)["eval_new_pair"][0] >= lazy["eval_new_pair"]["other_object"]
    assert controls.cell_scores(corpus, "eval_pictures")["picture_of"]["other_object"] == 1.0


# --- change 6: contradictions kept aside for eval_missing ---

def test_change_6_reserved_contradictions_are_told_nowhere_else(world):
    """M4R: full train used up nearly all 300 contradiction recipes. Half are reserved for eval_missing now,
    and no other split tells one; dev's contradictions are not train's."""
    reserved = {tuple(c) for c in world.plan["contradictions"]["eval_missing"]}
    assert len(reserved) == 150
    dev_contr = {tuple(c) for c in world.plan["contradictions"]["dev"]}
    train_contr = {tuple(c) for c in world.plan["contradictions"]["train"]}
    assert not reserved & dev_contr and not reserved & train_contr and not dev_contr & train_contr
    for split in W.SPLITS:
        for item in world.items(split):
            if item["label_kind"] == W.CONTRADICTION:
                cid = tuple(item["contradiction_id"])
                if split == "eval_missing":
                    assert cid in reserved
                else:
                    assert cid in (dev_contr if split == "dev" else train_contr), (split, cid)


def test_change_6_eval_missing_holds_both_labels_as_planned(world):
    """The full build's label counts (1 and 2) are as planned: 250 and 150 of 400 at full, and both present small."""
    items = world.items("eval_missing")
    labels = [i["label_kind"] for i in items]
    assert set(labels) == {W.MISSING, W.CONTRADICTION}
    full = W.World(world.seed, "full").items("eval_missing")
    counts = {k: sum(1 for i in full if i["label_kind"] == k) for k in (W.MISSING, W.CONTRADICTION)}
    assert counts == {W.MISSING: 250, W.CONTRADICTION: 150}, counts
    assert sum(1 for i in items if i["label_kind"] == W.CONTRADICTION) == 150  # exact, not by the draw


# --- change 7: the pools are split between dev and eval_known ---

def test_change_7_pools_are_split_and_dev_never_sees_an_eval_known_recipe(world):
    pools = world._pools()
    assert not pools["level_2_eval"] & pools["level_2_dev"] and not pools["chain_eval"] & pools["chain_dev"]
    train = world.items("train")
    assert not {world.recipe_key(i["recipe"]) for i in train} & pools["keys"]
    dev_keys = {world.recipe_key(i["recipe"]) for i in world.items("dev") if i["label_kind"] == W.ANSWERABLE and i["input_kind"] == 0}
    known = world.items("eval_known")
    assert not dev_keys & pools["eval_keys"]  # tuning on dev never sees an eval_known recipe
    assert dev_keys & {world.recipe_key(world._from_level_2_id("x", np.random.default_rng(0), rid, W.LEVEL_2_FORMS[:1])["recipe"]) for rid in pools["level_2_dev"]} | \
        {world.recipe_key(world._from_chain_id("x", np.random.default_rng(0), rid, W.CHAIN_FORMS[:1])["recipe"]) for rid in pools["chain_dev"]}
    for item in known:
        if item["label_kind"] == W.ANSWERABLE:
            assert world.recipe_key(item["recipe"]) in pools["eval_keys"]


# --- change 8: the G6 cell, a longer chain in a held-out form ---

def test_change_8_longer_chains_are_asked_in_held_out_forms_too(world):
    """G6 asks for longer chains in new sentence forms: a sub-cell of eval_longer_chains, both lengths."""
    held = set(world.plan["forms"][3]["held_out"])
    items = world.items("eval_longer_chains")
    new = [i for i in items if i["form"] in held]
    assert 0.35 < len(new) / len(items) < 0.65 and {i["length"] for i in new} == {3, 4}
    dev = [i for i in world.items("dev") if i["input_kind"] == 0 and i["length"] == 2 and i["form"] in held]
    assert len(dev) >= 20


def test_change_8_the_checker_refuses_longer_chains_in_one_kind_of_form(corpus, tmp_path):
    train_form = corpus.meta["plan"]["forms_train"]["3"][0]

    def change(arrays, questions):
        arrays["form_id"][:] = train_form

    root = _planted(corpus.root, tmp_path, change, split="eval_longer_chains")
    with pytest.raises(corpus_module.LeakageError, match="longer chains: 0 of"):
        corpus_module.check_leakage(corpus_module.load(root, with_vectors=False))


# --- change 9: cells reported apart ---

def test_change_9_cells_are_reported_apart(corpus):
    """By "on" and "of", by chain length, side against "cannot tell", and by form."""
    for name in ("train", "dev", "eval_new_pair", "eval_longer_chains", "eval_pictures"):
        cells = corpus_module.cells(corpus, name)
        assert any(k.startswith("ask_") for k in cells), name
        assert any(k.startswith("length_") for k in cells), name
        assert any(k.startswith("answer_") for k in cells), name
    assert {"ask_on", "ask_of"} <= set(corpus_module.cells(corpus, "eval_new_pair"))
    longer = corpus_module.cells(corpus, "eval_longer_chains")
    assert {"length_3_form_train", "length_3_form_held_out", "length_4_form_train", "length_4_form_held_out",
            "answer_side", "answer_cannot_tell"} <= set(longer)
    assert {"picture_on", "picture_of", "picture_where"} <= set(corpus_module.cells(corpus, "eval_pictures"))
    for cell in controls.cell_scores(corpus, "dev").values():
        assert 0 <= cell["bar"] <= 1 and cell["n"] > 0


# --- change 10: full counts, recomputed from the code ---

def test_change_10_full_counts_fill_every_split():
    """The sizes of the full build are capped by the recipe spaces of the plan; every split fills at seed 0."""
    w = W.World(0, "full")
    for split in W.SPLITS:
        items = w.items(split)
        assert len(items) == W.SIZES["full"][split], split


def test_change_10_counts_are_recorded_in_meta(corpus):
    summary = corpus.meta["summary"]
    for split in W.SPLITS:
        assert summary["split_counts"][split] == len(corpus.split(split))
        assert summary["picture_counts"][split] == int(corpus.split(split).input_kind.sum())
    assert summary["orientation_counts"]["train"]["0"] > 0 and summary["orientation_counts"]["train"]["1"] > 0


# --- the split plan ---

def test_held_out_forms_and_objects(world):
    plan = world.plan
    for level in (2, 3):
        assert len(plan["forms"][level]["held_out"]) == W.HELD_OUT_FORMS[level]
        assert not set(plan["forms"][level]["held_out"]) & set(plan["forms"][level]["train"])
    assert len(plan["objects"]["held_out"]) == W.HELD_OUT_OBJECTS
    assert set(plan["objects"]["train"]) == set(range(W.OLD_COUNT))
    assert set(plan["objects"]["transfer"]) <= set(plan["objects"]["held_out"])


def test_no_held_out_form_object_pair_or_triple_in_train(world):
    plan = world.plan
    held_forms = set(plan["forms"][2]["held_out"]) | set(plan["forms"][3]["held_out"])
    held_objects = set(plan["objects"]["held_out"])
    held_pairs = set(plan["pairs"]["eval_new_pair"])
    held_triples = set(plan["triples"]["eval_new_triple"])
    told_pairs, told_triples, used = set(), set(), set()
    for item in world.items("train"):
        assert item["form"] not in held_forms
        names = item["objects"]
        used |= set(names)
        told_pairs |= {frozenset(p) for p in itertools.combinations(names, 2)}
        told_triples |= {frozenset(t) for t in itertools.combinations(names, 3)}
    ids = {W.OBJECTS.index(n) for n in used}
    assert not ids & held_objects
    assert not told_pairs & held_pairs
    assert not told_triples & held_triples


def test_each_eval_split_changes_one_thing(world):
    plan = world.plan
    train_forms = set(plan["forms"][2]["train"]) | set(plan["forms"][3]["train"])
    train_objects = set(plan["objects"]["train"])
    held_objects = set(plan["objects"]["held_out"])

    def objects_of(split):
        return {W.OBJECTS.index(n) for item in world.items(split) for n in item["objects"]}

    def forms_of(split):
        return {item["form"] for item in world.items(split)}

    assert forms_of("eval_new_wording") <= set(plan["forms"][2]["held_out"]) | set(plan["forms"][3]["held_out"])
    assert not forms_of("eval_new_wording") & train_forms
    for split in ("eval_known", "eval_new_pair", "eval_new_triple", "eval_transfer", "eval_pictures"):
        assert forms_of(split) <= train_forms
    assert objects_of("eval_new_object") & held_objects and objects_of("eval_new_object") & train_objects
    assert objects_of("eval_transfer") & held_objects and objects_of("eval_transfer") & train_objects
    for split in ("eval_known", "eval_new_pair", "eval_new_triple", "eval_longer_chains", "eval_pictures"):
        assert not objects_of(split) & held_objects
    pairs = {frozenset(W.OBJECTS.index(n) for n in item["objects"]) for item in world.items("eval_new_pair")}
    assert pairs <= set(plan["pairs"]["eval_new_pair"])


def test_no_eval_recipe_in_train_except_new_wording_and_pictures(world):
    train_keys = world.train_keys()
    for split in W.SPLITS:
        if split in ("train", "eval_new_wording", "eval_pictures"):
            continue
        keys = [world.recipe_key(item["recipe"]) for item in world.items(split) if item["input_kind"] == 0]
        assert not set(keys) & train_keys, split
        assert len(set(keys)) == len(keys), split


def test_dev_text_recipes_are_not_train_recipes(world):
    train_keys = world.train_keys()
    dev = [i for i in world.items("dev") if i["input_kind"] == 0]
    assert not {world.recipe_key(i["recipe"]) for i in dev} & train_keys


def test_new_wording_repeats_training_recipes(world):
    train_keys = world.train_keys()
    keys = [world.recipe_key(item["recipe"]) for item in world.items("eval_new_wording")]
    assert set(keys) & train_keys


def test_pictures_show_the_scene_and_the_caption_lacks_the_answer(world):
    for split in ("eval_pictures", "train", "dev"):
        for item in world.items(split):
            if item["input_kind"] != 1:
                continue
            (a, side, b), = item["recipe"][0]
            picture = item["picture"]
            places = {p[0]: (p[1], p[2]) for p in picture}
            assert set(places) == {a, b}
            if W.AXIS[side] == 0:
                assert (places[a][0] < places[b][0]) == (side == "left")
            else:
                assert (places[a][1] < places[b][1]) == (side == "top")
            assert item["answer"] not in item["question"].rstrip("?").split()


def test_draw_picture_is_black_on_an_empty_recipe():
    assert W.draw_picture((), 32).max() == 0
    pixels = W.draw_picture(((W.OBJECTS[0], 0.5, 0.5, 0.9),), 32)
    assert pixels.shape == (32, 32) and pixels.dtype == np.uint8 and pixels.max() == 255


# --- the format ---

def test_format_matches_the_spec(corpus):
    meta = corpus.meta
    assert meta["version"] == build_world.VERSION == "m4-world-v2" and meta["dim"] == 768 and meta["teacher"] == "embeddinggemma-2"
    assert corpus.vocab[:4] == ["<pad>", "<bos>", "<eos>", "<unk>"]
    assert sorted(set(corpus.splits)) == sorted(W.SPLITS)
    assert isinstance(corpus.answers, list) and len(corpus.answers) >= 30
    for name, split in corpus.splits.items():
        n = meta["splits"][name]
        assert split.tokens.dtype == np.int32 and split.tokens.shape == (n, meta["token_length"])
        assert split.answer_id.dtype == np.int32 and split.answer_id.shape == (n,)
        assert split.answer_id.min() >= 0 and split.answer_id.max() < len(corpus.answers)
        assert split.input_kind.dtype == np.int8 and set(split.input_kind.tolist()) <= {0, 1}
        assert split.level.dtype == np.int8 and set(split.level.tolist()) <= {2, 3, 4}
        assert split.form_id.dtype == np.int16 and split.form_id.max() < W.N_FORMS
        assert split.objects.dtype == np.int32 and split.objects.shape == (n, K)
        assert split.label_kind.dtype == np.int8 and set(split.label_kind.tolist()) <= {0, 1, 2}
        assert split.group.dtype == np.int64 and len(set(split.group.tolist())) >= 2
        assert split.picture_orientation is not None and split.picture_orientation.dtype == np.int8
        assert set(split.picture_orientation[split.input_kind == 0].tolist()) <= {-1}
        assert set(split.picture_orientation[split.input_kind == 1].tolist()) <= {0, 1}
        if name == "eval_pictures":
            assert (split.input_kind == 1).all()
        elif name in ("train", "dev"):
            assert 0 < int(split.input_kind.sum()) < n
        else:
            assert (split.input_kind == 0).all()


def test_tokens_round_trip_through_the_vocabulary(corpus):
    from jepa_play.core import split_words
    bos, eos, unk = corpus.meta["tokens"].index("<bos>"), corpus.meta["tokens"].index("<eos>"), corpus.meta["tokens"].index("<unk>")
    for name, split in corpus.splits.items():
        for row in range(len(split)):
            ids = split.tokens[row]
            ids = ids[ids != 0]
            assert ids[0] == bos and ids[-1] == eos
            wanted = split_words(split.texts[row])
            assert len(ids) == len(wanted) + 2, (name, split.texts[row])
            for token, word in zip(ids[1:-1], wanted):
                if word in corpus.vocab:
                    assert corpus.vocab[token] == word
                else:
                    assert token == unk and name != "train"


def test_training_words_are_all_in_the_vocabulary(corpus):
    from jepa_play.core import split_words
    words = {w for text in corpus.split("train").texts for w in split_words(text)}
    assert words <= set(corpus.vocab)
    unk = corpus.meta["tokens"].index("<unk>")
    assert (corpus.split("train").tokens == unk).sum() == 0


def test_eval_unk_tokens_only_where_new_words_are_expected(corpus):
    unk = corpus.meta["tokens"].index("<unk>")
    counts = {name: int((split.tokens == unk).sum()) for name, split in corpus.splits.items()}
    for name in ("eval_known", "eval_new_pair", "eval_new_object", "eval_new_triple", "eval_transfer", "eval_missing", "eval_pictures"):
        assert counts[name] == 0, name  # the object names are in the vocabulary (change 2)
    assert counts["eval_new_wording"] > 0  # the held-out forms use words train never used


def test_loader_refuses_missing_vectors_when_asked(corpus):
    with pytest.raises(ValueError, match="no vectors"):
        corpus_module.load(corpus.root, with_vectors=True)


def test_loader_refuses_a_damaged_corpus(corpus, tmp_path):
    import shutil
    root = tmp_path / "damaged"
    shutil.copytree(corpus.root, root)
    with np.load(root / "dev.npz") as saved:
        arrays = {k: saved[k] for k in saved.files}
    arrays["answer_id"] = arrays["answer_id"][:-1]
    np.savez(root / "dev.npz", **arrays)
    with pytest.raises(ValueError, match="rows"):
        corpus_module.load(root, with_vectors=False)


def test_fingerprint_changes_with_the_data(corpus, tmp_path):
    import shutil
    assert len(corpus.fingerprint()) == 64
    root = tmp_path / "copy"
    shutil.copytree(corpus.root, root)
    assert corpus_module.load(root, with_vectors=False).fingerprint() == corpus.fingerprint()
    with np.load(root / "dev.npz") as saved:
        arrays = {k: saved[k] for k in saved.files}
    arrays["tokens"][0, 4] = 5
    np.savez(root / "dev.npz", **arrays)
    assert corpus_module.load(root, with_vectors=False).fingerprint() != corpus.fingerprint()


# --- the reader and the leakage checker ---

def test_reader_reads_every_item(corpus):
    objects = set(corpus.meta["objects"])
    for name, split in corpus.splits.items():
        for row, text in enumerate(split.texts):
            order, ask = corpus_module.read_question(text, objects)
            named = {n for _, a, b in order for n in (a, b)}
            field = {corpus.meta["objects"][o] for o in split.objects[row] if o >= 0}
            if split.input_kind[row] == 1:
                assert not order and ask[0] in ("on", "of", "where")
            else:
                assert named == field, text


def test_reader_folds_mirrors_and_question_order():
    objects = set(W.OBJECTS)
    a = corpus_module.recipe_key("the ball is left of the star. where is the ball from the star?", objects)
    b = corpus_module.recipe_key("the star is right of the ball. where is the star from the ball?", objects)
    c = corpus_module.recipe_key("the ball is left of the star. where is the star from the ball?", objects)
    assert a == b == c
    d = corpus_module.recipe_key("the ball is left of the star, the star is left of the cat. where is the ball from the cat?", objects)
    assert d != a


def test_clean_corpus_passes(corpus):
    report = corpus_module.check_leakage(corpus)
    assert report["ok"] and report["problems"] == []
    assert report["split"]["eval_new_wording_forms"] == sorted(set(report["split"]["forms_held_out"]))


def _planted(corpus_root, tmp_path, change, split="train"):
    """A copy of the corpus with one planted leak."""
    import shutil
    root = tmp_path / "planted"
    shutil.copytree(corpus_root, root)
    with np.load(root / f"{split}.npz") as saved:
        arrays = {k: saved[k] for k in saved.files}
    questions = json.loads((root / "questions.json").read_text())
    change(arrays, questions)
    np.savez(root / f"{split}.npz", **arrays)
    (root / "questions.json").write_text(json.dumps(questions))
    return root


def test_checker_catches_a_held_out_form_in_train(corpus, tmp_path):
    held_form = corpus.meta["plan"]["forms_held_out"]["2"][0]

    def change(arrays, questions):
        arrays["form_id"][0] = held_form

    root = _planted(corpus.root, tmp_path, change)
    with pytest.raises(corpus_module.LeakageError, match="forms: held-out forms"):
        corpus_module.check_leakage(corpus_module.load(root, with_vectors=False))


def test_checker_catches_a_held_out_object_in_train(corpus, tmp_path):
    meta = corpus.meta
    held_object = meta["plan"]["objects_held_out"][0]
    name = meta["objects"][held_object]
    new_object = json.loads((corpus.root / "questions.json").read_text())["eval_new_object"]
    text = next(t for t in new_object if name in t)

    def change(arrays, questions):
        arrays["objects"][0] = (held_object, *arrays["objects"][0][1:])
        questions["train"][0] = text

    root = _planted(corpus.root, tmp_path, change)
    with pytest.raises(corpus_module.LeakageError, match="objects: held-out objects"):
        corpus_module.check_leakage(corpus_module.load(root, with_vectors=False))


def test_checker_catches_an_eval_recipe_in_train(corpus, tmp_path):
    text = json.loads((corpus.root / "questions.json").read_text())["eval_known"][0]

    def change(arrays, questions):
        questions["train"][0] = text

    root = _planted(corpus.root, tmp_path, change)
    with pytest.raises(corpus_module.LeakageError, match="recipes: .* eval_known"):
        corpus_module.check_leakage(corpus_module.load(root, with_vectors=False))


def test_checker_catches_a_dev_recipe_in_train(corpus, tmp_path):
    """Change 7: a recipe of dev that train also has is a leak, so tuning on dev is not tuning on train."""
    text = next(t for t in json.loads((corpus.root / "questions.json").read_text())["dev"])

    def change(arrays, questions):
        questions["train"][0] = text

    root = _planted(corpus.root, tmp_path, change)
    with pytest.raises(corpus_module.LeakageError, match="recipes: .* text items of dev"):
        corpus_module.check_leakage(corpus_module.load(root, with_vectors=False))


def test_checker_catches_a_held_out_pair_told_in_train(corpus, tmp_path):
    meta = corpus.meta
    pair = meta["plan"]["pairs_held_out"][0]
    a, b = (meta["objects"][i] for i in pair)
    text = f"the {a} is left of the {b}. what is on the left?"

    def change(arrays, questions):
        arrays["objects"][0] = (*pair, *arrays["objects"][0][2:])
        questions["train"][0] = text

    root = _planted(corpus.root, tmp_path, change)
    with pytest.raises(corpus_module.LeakageError, match="pairs: .* held-out pairs"):
        corpus_module.check_leakage(corpus_module.load(root, with_vectors=False))


def test_checker_catches_the_answer_word_in_a_picture_caption(corpus, tmp_path):
    answer = corpus.answers[corpus.split("eval_pictures").answer_id[0]]

    def change(arrays, questions):
        questions["eval_pictures"][0] = f"i see the {answer}. what is on the left?"

    root = _planted(corpus.root, tmp_path, change, split="eval_pictures")
    with pytest.raises(corpus_module.LeakageError, match="pictures: .* contains the answer word"):
        corpus_module.check_leakage(corpus_module.load(root, with_vectors=False))


def test_checker_catches_a_picture_input_outside_its_splits(corpus, tmp_path):
    def change(arrays, questions):
        arrays["input_kind"][0] = 1
        arrays["picture_orientation"][0] = 0

    root = _planted(corpus.root, tmp_path, change, split="eval_known")
    with pytest.raises(corpus_module.LeakageError, match="pictures: eval_known has 1 picture inputs"):
        corpus_module.check_leakage(corpus_module.load(root, with_vectors=False))


def test_checker_catches_a_long_chain_in_train(corpus, tmp_path):
    text = next(t for t in json.loads((corpus.root / "questions.json").read_text())["eval_longer_chains"] if t.count(" the ") >= 6)

    def change(arrays, questions):
        questions["train"][0] = text

    root = _planted(corpus.root, tmp_path, change)
    with pytest.raises(corpus_module.LeakageError, match="lengths|recipes"):
        corpus_module.check_leakage(corpus_module.load(root, with_vectors=False))


def test_checker_catches_a_pool_recipe_told_in_train(corpus, tmp_path):
    text = json.loads((corpus.root / "questions.json").read_text())["eval_known"][0]

    def change(arrays, questions):
        questions["train"][0] = text

    root = _planted(corpus.root, tmp_path, change)
    with pytest.raises(corpus_module.LeakageError, match="pools: .* held-out pool recipes are told in train"):
        corpus_module.check_leakage(corpus_module.load(root, with_vectors=False))


def test_checker_catches_an_eval_pool_recipe_in_dev(corpus, tmp_path):
    """Change 7: dev may not hold an eval_known recipe."""
    text = json.loads((corpus.root / "questions.json").read_text())["eval_known"][0]

    def change(arrays, questions):
        questions["dev"][0] = text
        arrays["input_kind"][0] = 0
        arrays["picture_orientation"][0] = -1

    root = _planted(corpus.root, tmp_path, change, split="dev")
    with pytest.raises(corpus_module.LeakageError, match="pools: .* dev items use an eval_known recipe"):
        corpus_module.check_leakage(corpus_module.load(root, with_vectors=False))


def test_checker_catches_one_orientation(corpus, tmp_path):
    """Change 1: a split where the first object is always on the left or top is refused."""
    split = corpus.split("eval_new_pair")
    flipped = _one_orientation_texts(corpus, split)

    def change(arrays, questions):
        questions["eval_new_pair"] = flipped

    root = _planted(corpus.root, tmp_path, change, split="eval_new_pair")
    with pytest.raises(corpus_module.LeakageError, match="orientations: eval_new_pair"):
        corpus_module.check_leakage(corpus_module.load(root, with_vectors=False))


def test_checker_catches_a_label_phrase(corpus, tmp_path):
    """Change 4: a label phrase anywhere is refused."""
    questions = json.loads((corpus.root / "questions.json").read_text())

    def change(arrays, questions):
        questions["train"][0] = "the ball is left of the star. that is all i know. where is the ball from the star?"

    root = _planted(corpus.root, tmp_path, change)
    with pytest.raises(corpus_module.LeakageError, match="labels: train has 1 items with a label phrase"):
        corpus_module.check_leakage(corpus_module.load(root, with_vectors=False))


def test_checker_catches_a_reserved_contradiction_in_train(corpus, tmp_path):
    """Change 6: a recipe reserved for eval_missing, told in train, is refused."""
    meta = corpus.meta
    pair, axis = meta["plan"]["contradictions_eval_missing"][0]
    a, b = (meta["objects"][i] for i in pair)
    side, other = (("left", "right") if axis == 0 else ("above", "below"))
    text = f"the {a} is {side} the {b}, the {a} is {other} the {b}. where is the {a} from the {b}?"

    def change(arrays, questions):
        questions["train"][0] = text

    root = _planted(corpus.root, tmp_path, change)
    with pytest.raises(corpus_module.LeakageError, match="contradictions: 1 train"):
        corpus_module.check_leakage(corpus_module.load(root, with_vectors=False))


def test_checker_catches_a_missing_object_name_in_the_vocabulary(corpus, tmp_path):
    """Change 2: a held-out object name missing from the vocabulary is refused."""
    import shutil
    root = tmp_path / "novocab"
    shutil.copytree(corpus.root, root)
    vocab = json.loads((root / "vocab.json").read_text())
    name = corpus.meta["objects"][corpus.meta["plan"]["objects_held_out"][0]]
    vocab[vocab.index(name)] = "zzz"
    (root / "vocab.json").write_text(json.dumps(vocab))
    with pytest.raises(corpus_module.LeakageError, match="vocab: 1 object names are not in vocab.json"):
        corpus_module.check_leakage(corpus_module.load(root, with_vectors=False))


def test_strict_false_reports_without_raising(corpus, tmp_path):
    def change(arrays, questions):
        arrays["form_id"][0] = corpus.meta["plan"]["forms_held_out"]["2"][0]

    root = _planted(corpus.root, tmp_path, change)
    report = corpus_module.check_leakage(corpus_module.load(root, with_vectors=False), strict=False)
    assert not report["ok"] and any("held-out forms" in p for p in report["problems"])


# --- the controls ---

def test_script_solver_scores_one_everywhere(corpus):
    scores = controls.script_scores(corpus)
    for name, score in scores.items():
        if name not in ("eval_missing", "eval_pictures"):
            assert score == 1.0, name
    assert scores["eval_pictures"] is None and scores["eval_missing"] is None


def test_text_solver_says_cannot_tell_on_every_missing_and_contradiction_item(corpus):
    """From the text alone, with no label and no phrase: a dropped fact or two contrary facts leave the ends
    undecidable."""
    objects = set(corpus.meta["objects"])
    for name in ("train", "dev", "eval_missing"):
        split = corpus.split(name)
        for row in np.flatnonzero(split.label_kind != 0):
            order, ask = corpus_module.read_question(split.texts[row], objects)
            assert controls.solve_text(order, ask) == "cannot tell", split.texts[row]


def test_lazy_readers_are_below_one_and_show_the_known_shortcuts(corpus):
    lazy = controls.lazy_scores(corpus)
    for name, scores in lazy.items():
        if "commonest" in scores:
            assert scores["commonest"] < 1 and scores["word_bag"] < 1
    assert lazy["eval_longer_chains"]["end_facts"] > 0.75  # the J08 shortcut is present on longer chains
    assert lazy["eval_new_triple"]["end_facts"] == 1.0  # a triple has no other facts
    assert 0.25 < lazy["eval_known"]["one_fact"] < 0.5  # eval_known keeps the turning share
    assert lazy["eval_new_pair"]["commonest"] == 0.0  # nothing to memorise on new pairs
    assert lazy["eval_new_object"]["commonest"] == 0.0
    assert lazy["eval_pictures"]["picture_commonest"] < 0.15  # the commonest training object, on object asks


def test_lazy_scores_need_train(corpus):
    import dataclasses
    broken = dataclasses.replace(corpus, splits={k: v for k, v in corpus.splits.items() if k != "train"})
    with pytest.raises(KeyError):
        controls.lazy_scores(broken)


# --- embed_world's protocol: no eval split without --allow-eval ---

def test_embed_refuses_an_eval_split_without_allow_eval(corpus):
    from experiments import embed_world
    meta = json.loads((corpus.root / "meta.json").read_text())
    assert embed_world.choose_splits(meta) == ["train", "dev"]  # the default never touches an eval split
    assert embed_world.choose_splits(meta, ["train", "dev"]) == ["train", "dev"]
    assert embed_world.choose_splits(meta, ["train,dev"]) == ["train", "dev"]  # as the brief writes it
    with pytest.raises(SystemExit, match="refusing to embed \\['eval_known'\\]"):
        embed_world.choose_splits(meta, ["train", "eval_known"])
    with pytest.raises(SystemExit, match="refusing"):
        embed_world.choose_splits(meta, ["eval_pictures"])
    assert embed_world.choose_splits(meta, ["train", "eval_known"], allow_eval=True) == ["train", "eval_known"]
    with pytest.raises(SystemExit, match="unknown splits"):
        embed_world.choose_splits(meta, ["nope"])
