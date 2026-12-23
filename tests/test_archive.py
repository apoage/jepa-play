import numpy as np
import pytest

from jepa_play.archive import NOTHING, Archive, fee, fit_confidence


def make(texts, vectors):
    return Archive(texts, np.array(vectors, float), ["test"] * len(texts), ["2026-12-23"] * len(texts))


def test_exact_hit():
    vectors = np.random.default_rng(0).normal(size=(50, 8))
    archive = make([f"t{i}" for i in range(50)], vectors)
    found = archive.search(3 * vectors)  # length does not matter
    assert found.row.tolist() == list(range(50))
    np.testing.assert_allclose(found.similarity, 1, atol=1e-6)
    assert (found.gap > 0).all()


def test_same_as_slow_search():
    rng = np.random.default_rng(1)
    texts = [f"t{i % 7}" for i in range(40)]
    vectors, queries, allowed = rng.normal(size=(40, 5)), rng.normal(size=(30, 5)), rng.random((30, 40)) < 0.5
    found = make(texts, vectors).search(queries, allowed)
    for q in range(30):
        cosine = {i: queries[q] @ vectors[i] / np.linalg.norm(queries[q]) / np.linalg.norm(vectors[i])
                  for i in range(40) if allowed[q, i]}
        best = max(cosine, key=cosine.get)
        other = max(c for i, c in cosine.items() if texts[i] != texts[best])
        assert found.row[q] == best
        assert found.gap[q] == pytest.approx(cosine[best] - other, abs=1e-5)


def test_removed_answer():
    archive = make(["ball", "star", "ball"], [[1, 0], [0, 1], [1, 0.1]])
    query = [[1, 0]]
    assert archive.texts[archive.search(query).row[0]] == "ball"
    assert archive.remove("ball") == 2
    found = archive.search(query)
    assert archive.texts[found.row[0]] == "star"  # something is always nearest ...
    assert found.similarity[0] < 0.01  # ... but it is far away
    assert archive.remove("ball") == 0
    assert len(archive) == len(archive.sources) == len(archive.dates) == 1


def test_duplicates_support_each_other():
    archive = make(["ball", "ball", "star"], [[1, 0], [1, 0], [0, 1]])
    assert archive.search([[1, 0]]).gap[0] == pytest.approx(1)
    # The same place with another text is a tie: no gap at all.
    assert make(["ball", "star"], [[1, 0], [1, 0]]).search([[1, 0]]).gap[0] == 0
    # Only one text: the gap goes to the far end.
    assert make(["ball", "ball"], [[1, 0], [1, 0]]).search([[1, 0]]).gap[0] == pytest.approx(2)


def test_empty_archive():
    found = Archive().search(np.ones((3, 4)))
    assert found.row.tolist() == [NOTHING] * 3 and found.gap.tolist() == [0] * 3
    archive = make(["ball"], [[1, 0]])
    assert archive.search([[1, 0]], np.array([[False]])).row.tolist() == [NOTHING]
    archive.remove("ball")
    assert archive.search([[1, 0]]).row.tolist() == [NOTHING]


def test_bad_entries_stop():
    with pytest.raises(ValueError):
        Archive(["ball"], np.ones((1, 2)), [], ["today"])
    with pytest.raises(ValueError):
        make(["ball"], [[np.nan, 1]])


def test_threshold_is_the_best_one():
    """Against trying every possible threshold."""
    rng = np.random.default_rng(2)
    for _ in range(50):
        scores = rng.integers(0, 15, 60) / 10  # with ties
        right = rng.random(60) < scores / 1.4
        confidence = fit_confidence(scores, right)
        assert (np.diff(confidence.chances) > 0).all()
        mine = fee(scores >= confidence.threshold(), right).sum()
        assert mine == pytest.approx(max(fee(scores >= t, right).sum() for t in [*np.unique(scores), np.inf]))
        assert ((confidence(scores) > 0.75) == (scores >= confidence.threshold())).all()
        assert confidence(scores).mean() == pytest.approx(right.mean())


def test_never_pays():
    confidence = fit_confidence(np.arange(10.0), np.arange(10) % 2 == 0)
    assert confidence.threshold() == np.inf
    assert confidence(np.array([-5.0, 50.0])).tolist() == [confidence.chances[0], confidence.chances[-1]]


def test_fee():
    assert fee(np.array([True, True, False]), np.array([True, False, False])).tolist() == [1, -3, 0]


# --- the experiment ---


def test_situations():
    from experiments.answer_search import masks

    entry_answer = np.array([0, 1, 0, 1, 2, 2])
    own, right = np.array([1, 4]), np.array([1, 2])
    seen = masks(own, right, entry_answer, 3)
    assert seen["stored"].tolist() == [[1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 1, 0]]  # always three entries, the own card is one
    assert seen["unstored"].tolist() == [[1, 0, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]]
    assert seen["removed"].tolist() == [[1, 0, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0]]
    everything = masks(own, right, entry_answer, 6)
    assert everything["stored"].all() and everything["unstored"].sum(1).tolist() == [5, 5]
    assert everything["removed"].tolist() == [[1, 0, 1, 0, 1, 1], [1, 1, 1, 1, 0, 0]]


def made_up_results(rng, n):
    return {s: (rng.integers(0, 3, n), rng.random(n).astype(np.float32), rng.random(n).astype(np.float32))
            for s in ("stored", "unstored", "removed")}


def test_threshold_ignores_test_cards():
    from experiments.answer_search import judge

    rng = np.random.default_rng(0)
    results, right, tune = made_up_results(rng, 400), rng.integers(0, 3, 400), np.arange(400) < 200
    results["stored"][0][:200] = np.where(results["stored"][2][:200] > 0.5, right[:200], 0)
    stated, fitted = judge(results, right, tune)
    other = made_up_results(np.random.default_rng(1), 400)
    for s in results:
        for old, new in zip(results[s], other[s]):
            old[200:] = new[200:]
    right[200:] = (right[200:] + 1) % 3
    again, fitted_again = judge(results, right, tune)
    assert fitted == fitted_again
    assert all((stated[s][:200] == again[s][:200]).all() for s in stated)
    right[:200] = (right[:200] + 1) % 3  # but it does listen to the tune cards
    assert judge(results, right, tune)[1] != fitted


def test_removed_answer_is_never_right():
    from experiments.answer_search import is_right

    result = (np.array([1, 1]), np.ones(2), np.array([0.5, 0.0]))
    assert is_right(result, np.array([1, 1]), "stored").tolist() == [True, False]  # the second is a tie of two texts
    assert not is_right(result, np.array([1, 1]), "removed").any()


def test_stored_cards():
    from experiments.answer_search import stored_cards
    from jepa_play.cards.ladder import _partial_readers, make_ladder

    cards = make_ladder(0)
    stored = stored_cards(cards, 0)
    assert [len(stored[level]) for level in (1, 2, 3)] == [21, 2824, 10_000]
    new_forms = {q for c in cards if c["split"] == "test_wording" for q in c["questions"]}
    tune_1 = {q for c in cards if c["level"] == 1 and c["split"] == "train" for q in c["questions"][-3:]}
    for level, entries in stored.items():
        assert len({e[0] for e in entries}) == len(entries)
        assert not {e[1] for e in entries} & (new_forms | tune_1)
        assert {c["recipe"] for c in cards if c["level"] == level} <= {e[0] for e in entries}
    # Reading both end facts solves a triple, so it checks the answers of the extra cards.
    for recipe, _, answer, source in stored[3]:
        if source.startswith("extra") and len(recipe[0]) == 2:
            assert _partial_readers({"recipe": recipe})[1] == answer


def test_right_above_wrong():
    from experiments.answer_search import right_above_wrong

    scores, hit = np.array([0.1, 0.5, 0.5, 0.9]), np.array([False, False, True, True])
    assert right_above_wrong(scores, hit) == pytest.approx((1 + 0.5 + 1 + 1) / 4)
    assert right_above_wrong(scores, np.ones(4, bool)) is None


def made_up_measures(top1, stated=0.9):
    """`top1` {(level, player): share right}; everything else is 0."""
    from experiments import answer_search as s

    cells = {level: {} for level in ("2", "3")}
    for level in (2, 3):
        for situation in s.SITUATIONS:
            for player in [s.MAIN, *s.QUESTION]:
                cells[str(level)][f"{level} | test_combination || {s.LARGEST[level]} || {situation} || {player}"] = {
                    "top1": top1.get((level, player), 0.0), "fee": 0.0}
    return {"levels": {level: {"cells": some} for level, some in cells.items()}}


def test_kill_rule_needs_both_levels_and_the_best_baseline():
    from experiments.answer_search import MAIN, QUESTION, decide

    passed = lambda **more: decide([made_up_measures({(2, MAIN): 0.9, (3, MAIN): 0.9, (2, QUESTION[1]): 0.5 + seed / 100, **more["top1"]})
                                    for seed in range(5)])["kill rule passed"]
    assert passed(top1={})
    assert not passed(top1={(3, MAIN): 0.0})  # one level is not enough
    for question in QUESTION:  # one good baseline is enough to fail
        assert not passed(top1={(3, question): 0.95})


def test_answers_only_above_75_percent():
    from experiments.answer_search import summary

    hit = np.array([True, True, False, True])
    one = summary(np.zeros(4, int), hit, np.array([0.3, 0.75, 0.76, 0.9]), None, ["ball"], "stored")
    assert one["answered"] == 0.5 and one["fee"] == pytest.approx((1 - 3) / 4)


def small_world(rng):
    """Real level 3 cards with made-up teacher vectors. Tune questions find their card best around the centre,
    test questions around zero."""
    from jepa_play.cards.ladder import make_ladder

    every = [c for c in make_ladder(0) if c["level"] == 3]
    cards = [c for split, n in (("train", 60), ("tune", 20), ("test_combination", 60)) for c in [c for c in every if c["split"] == split][:n]]
    cards = [{**c, "questions": c["questions"][:3], "wordings": c["wordings"][:3]} for c in cards]
    flat = [(i, w, text) for i, c in enumerate(cards) for w, text in enumerate(c["questions"])]
    split, answers = np.array([cards[i]["split"] for i, _, _ in flat]), sorted({c["answer"] for c in cards})
    centre, teacher = 3 * rng.normal(size=16), {}
    for card in cards:
        key = centre + rng.normal(size=16)
        for w, text in enumerate(card["questions"]):  # wording 0 is the stored one
            far = centre + (key - centre) / 2 if card["split"] == "tune" else 3 * key
            teacher[text] = key if w == 0 or card["split"] == "train" else far
    table = {
        "cards": cards, "texts": [t for _, _, t in flat], "card": np.array([i for i, _, _ in flat]), "wording": np.array([w for _, w, _ in flat]),
        "level": np.full(len(flat), 3), "split": split, "answers": answers, "train": split == "train", "tune": split == "tune",
        "answer_id": np.array([answers.index(cards[i]["answer"]) for i, _, _ in flat]), "teacher": teacher,
        "answer_vectors": rng.normal(size=(len(answers), 16)), "mean": np.zeros(16),
    }
    table["class"] = table["answer_id"]
    stored = [(c["recipe"], c["questions"][0], c["answer"], "ladder") for c in cards]
    return table, [stored[i] for i in rng.permutation(len(stored))]


def test_the_way_from_cards_to_scores(monkeypatch):
    from experiments import answer_search as s

    monkeypatch.setitem(s.SIZES, 3, [100, None])
    monkeypatch.setitem(s.LARGEST, 3, "all")
    table, stored = small_world(np.random.default_rng(0))
    numbers, kept = s.measure_level(3, table, stored, {s.MAIN: table["answer_vectors"][table["answer_id"]].astype(np.float32)})
    cell = lambda player, situation="stored": numbers["cells"][f"3 | test_combination || all || {situation} || {player}"]
    # Of three texts per tune or test card, the stored one is left out.
    assert numbers["texts left out, same as stored"] == 80 and cell(s.MAIN)["n"] == 120
    assert not {table["texts"][i] for i in kept["rows"]} & {e[1] for e in stored}
    assert cell(s.MAIN)["top1"] == 1 and cell(s.MAIN, "removed")["top1"] == 0
    # Tune says "centred", although the test cards would all be right with "raw": the same direction as their stored text.
    assert numbers["centring"][s.QUESTION[1]] == "centred"
    assert cell(s.QUESTION[1])["top1"] < 1
    for card in table["cards"]:  # when every text lies on its stored one, question search must be perfect
        for text in card["questions"]:
            table["teacher"][text] = table["teacher"][card["questions"][0]]
    numbers, _ = s.measure_level(3, table, stored, {})
    assert cell(s.QUESTION[1])["top1"] == 1 and cell(s.QUESTION[0])["top1"] < 0.9


# --- settled afterwards ---


def test_classifier_with_confidence():
    from experiments.answer_search import with_outputs

    outputs = np.log([[0.6, 0.3, 0.1], [0.1, 0.2, 0.7]])
    ids, own, right = np.array([0, 1, 0, 1]), np.array([0, 1]), np.array([0, 1])
    free = with_outputs(outputs, right, own, ids)
    assert free["stored"][0].tolist() == [0, NOTHING]  # answer 2 is not in the archive
    assert free["removed"][0].tolist() == [NOTHING, NOTHING]
    np.testing.assert_allclose(free["stored"][1], [np.log(0.6 / 0.4), -np.inf])
    np.testing.assert_allclose(free["stored"][2], [np.log(2), 0])
    limited = with_outputs(outputs, right, own, ids, [0, 1])
    assert limited["stored"][0].tolist() == [0, 1]
    np.testing.assert_allclose(limited["stored"][1], np.log([2, 2]))


def test_twin_mask():
    from experiments.answer_search import twin_groups, twin_mask

    left, right, other = (("a", "left", "b"),), (("b", "left", "a"),), (("a", "left", "c"),)
    entries = [((facts, ask),) for facts, ask in ((other, 1), (right, 1), (left, 1), (other, 2), (left, 2), (right, 2))]
    group, facts = twin_groups(entries)
    seen, twins = twin_mask(np.array([2]), group, facts, 4, True)
    assert twins.tolist() == [[0, 1, 0, 0, 0, 1]]  # same facts with another question are no twins
    assert seen.tolist() == [[1, 1, 1, 0, 0, 1]]
    assert twin_mask(np.array([2]), group, facts, 3, False)[0].tolist() == [[1, 0, 1, 1, 0, 0]]
    assert twin_mask(np.array([2]), group, facts, 6, False)[0].tolist() == [[1, 0, 1, 1, 1, 0]]
