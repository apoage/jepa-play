"""The tiny core on small sizes, CPU."""
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jepa_play import core
from jepa_play.sigreg import sigreg

SMALL = core.Config(width=32, layers=2, heads=2, state=32, batch=(8, 12, 12), steps=400, rate=3e-3, dropout=0.0,
                    weight_decay=0.0, thinking=2, outputs=20)
KEY = jax.random.key(0)


def config_for(arm, **changes):
    return replace(SMALL, arm=arm, outputs=6 if arm == "classes" else 20, **changes)


def toy_data(texts=32, answers=6):
    """Random texts with random answers: can only be learned by heart."""
    rng = np.random.default_rng(0)
    numbers = rng.integers(2, 30, (texts, 9)).astype(np.int32)
    numbers[::2, 6:] = core.PAD
    targets, _ = core.scaled_targets(rng.normal(size=(answers, 20)), np.zeros(20))
    levels = np.array_split(np.arange(texts), 3)
    rows = np.stack([np.resize(level, texts) for level in levels])
    return {"numbers": jnp.array(numbers), "answer_id": jnp.array(rng.integers(0, answers, texts)), "targets": jnp.array(targets),
            "rows": jnp.array(rows), "count": jnp.array([len(level) for level in levels])}


def train(config, data, key=KEY, steps=None):
    params, state = core.start(config, key)
    return jax.jit(lambda p, s: core.train_part(p, s, data, key, 0, config, steps or config.steps))(params, state)


def test_words_keep_their_order_and_new_ones_are_unknown():
    vocabulary = core.make_vocabulary(["a left of b.", "b?"])
    rows = core.encode_words(["a left of b.", "b left of a.", "zebra b"], vocabulary, 6)
    assert sorted(rows[0]) == sorted(rows[1]) and (rows[0] != rows[1]).any()
    assert rows[2].tolist() == [core.UNKNOWN, vocabulary["b"], 0, 0, 0, 0]
    with pytest.raises(ValueError):
        core.encode_words(["a b a b"], vocabulary, 3)


def test_real_size_is_under_two_million():
    shapes = eqx.filter_eval_shape(core.Core, core.Config(), KEY)
    assert sum(np.prod(x.shape) for x in jax.tree.leaves(shapes) if isinstance(x, jax.ShapeDtypeStruct)) < 2_000_000


def test_padding_changes_nothing_but_order_does():
    model = core.Core(SMALL, KEY)
    text = jnp.array([5, 6, 7, 8])
    state = model.encode(text)
    np.testing.assert_allclose(state, model.encode(jnp.array([5, 6, 7, 8, 0, 0, 0])), atol=1e-5)
    assert jnp.abs(state - model.encode(jnp.array([8, 6, 7, 5]))).max() > 1e-3


def test_thinking_repeats_one_block():
    model = core.Core(SMALL, KEY)
    state = jax.random.normal(KEY, (SMALL.state,))
    path = model.think(state, 8)
    np.testing.assert_allclose(model.think(path[2], 1)[0], path[3], atol=1e-5)
    _, outputs = core.run_core(model, np.array([[5, 6, 7]]), (1, 2, 8), chunk=4)
    np.testing.assert_allclose(outputs[8][0], model.answer(model.think(model.encode(jnp.array([5, 6, 7])), 8)[-1]), atol=1e-5)
    assert np.abs(outputs[1] - outputs[2]).max() > 1e-3


@pytest.mark.parametrize("arm", core.ARMS)
def test_learns_32_cards_by_heart(arm):
    data = toy_data()
    config = config_for(arm, sigreg_weight=0.05)
    params, _, losses = train(config, data)
    model = core.with_parameters(config, params)
    guess = core.run_core(model, np.asarray(data["numbers"]), (2,))[1][2]
    scores = guess if arm == "classes" else guess @ np.asarray(data["targets"]).T
    assert (scores.argmax(1) == np.asarray(data["answer_id"])).all()
    if arm == "sigreg":  # its regulariser stays above zero, so look at the error alone
        assert core.mse(guess, data["targets"][data["answer_id"]]) < 0.05
    else:
        assert float(losses[-20:].mean()) < 0.03


@pytest.mark.parametrize("arm", core.ARMS)
def test_loss_reads_the_input(arm):
    data, config = toy_data(), config_for(arm)
    params, _, _ = train(config, data)
    model = core.with_parameters(config, params)
    target = data["targets"][data["answer_id"]]
    right = core.loss_of(model, config, data["numbers"], target, data["answer_id"], KEY)
    swapped = core.loss_of(model, config, jnp.roll(data["numbers"], 1, 0), target, data["answer_id"], KEY)
    assert float(swapped) > float(right) + 0.3


def test_same_seed_same_result_and_cutting_a_run_changes_nothing():
    data, config = toy_data(), config_for("sigreg", dropout=0.1, steps=30)
    one, two = train(config, data), train(config, data)
    assert all((a == b).all() for a, b in zip(jax.tree.leaves(one), jax.tree.leaves(two)))
    params, state = core.start(config, KEY)
    params, state, first = core.train_part(params, state, data, KEY, 0, config, 10)
    params, state, rest = core.train_part(params, state, data, KEY, 10, config, 20)
    np.testing.assert_allclose(jnp.concatenate([first, rest]), one[2], rtol=1e-3)
    other = train(config, data, jax.random.key(1))
    assert (other[2] != one[2]).any()


def test_batches_have_the_asked_levels():
    data = toy_data()
    rows = np.asarray(core.draw_batch(data, SMALL, KEY))
    level = np.repeat([0, 1, 2], [len(part) for part in np.array_split(np.arange(32), 3)])
    assert np.bincount(level[rows]).tolist() == list(SMALL.batch)


def test_repeated_answers_are_no_wrong_answers():
    target = jnp.eye(3)[jnp.array([0, 0, 1])]
    answer_id = jnp.array([0, 0, 1])
    # A perfect guess: only the one other answer is left as a wrong one.
    assert float(core.info_nce(target, target, answer_id, 0.1)) == pytest.approx(
        float(np.mean([np.log(1 + np.exp(-10))] * 2 + [np.log(1 + 2 * np.exp(-10))])), abs=1e-6)
    # Without the mask the repeated answer would cost log 2.
    assert float(core.info_nce(target, target, jnp.arange(3), 0.1)) > 0.4


def test_average_answer_costs_about_one():
    vectors = np.random.default_rng(0).normal(size=(24, 768)) + 5
    targets, scale = core.scaled_targets(vectors, vectors.mean(0))
    assert float(core.mse(0 * targets, targets)) == pytest.approx(1, abs=1e-5)
    np.testing.assert_allclose(targets / scale + vectors.mean(0), vectors, atol=1e-5)


def test_only_sigreg_arm_regularises_the_state():
    data = toy_data()
    target = data["targets"][data["answer_id"]]
    params, _ = core.start(config_for("mse"), KEY)
    model = core.with_parameters(config_for("mse"), params)

    def loss(arm, weight):
        return float(core.loss_of(model, config_for(arm, sigreg_weight=weight), data["numbers"], target, data["answer_id"], KEY))

    assert loss("sigreg", 0.0) == loss("mse", 1.0)
    assert loss("sigreg", 1.0) > loss("sigreg", 0.0)
    # It is the state that is regularised, not the output of the head.
    states = jax.vmap(model.encode)(data["numbers"])
    assert loss("sigreg", 1.0) - loss("mse", 1.0) == pytest.approx(float(sigreg(states, jax.random.split(KEY)[1])), rel=1e-3)
    assert loss("infonce", 1.0) == loss("infonce", 0.0)
    control = config_for("classes")
    model = core.with_parameters(control, core.start(control, KEY)[0])
    assert loss("classes", 1.0) == loss("classes", 0.0)


def test_no_dropout_when_the_core_is_used():
    params, _ = core.start(SMALL, KEY)
    numbers = np.array([[5, 6, 7, 8]], np.int32)
    with_dropout, without = [core.run_core(core.with_parameters(replace(SMALL, dropout=p), params), numbers, (1, 2), chunk=2) for p in (0.5, 0.0)]
    np.testing.assert_array_equal(with_dropout[0], without[0])
    np.testing.assert_array_equal(with_dropout[1][2], without[1][2])


def test_effective_rank():
    rng = np.random.default_rng(0)
    assert core.effective_rank(np.ones((50, 8))) == 0
    assert core.effective_rank(rng.normal(size=(500, 1)) * np.ones(8)) == pytest.approx(1, abs=1e-3)
    assert core.effective_rank(rng.normal(size=(5000, 8))) > 7.9


# --- the script ---


@pytest.fixture(scope="module")
def table():
    from experiments import tiny_core

    if not (tiny_core.j07.OUT / "predictions_seed0.npz").exists():
        pytest.skip("J07's saved answers are not on this machine")
    return tiny_core.make_rows(0)


def test_rows_are_those_of_j07(table):
    from experiments import tiny_core

    texts = tiny_core.j07.texts_of(0)
    old = tiny_core.j07.make_table(table["cards"], dict.fromkeys(texts, np.zeros(2)))
    for key in ("texts", "answers"):
        assert old[key] == table[key]
    for key in ("card", "level", "split", "answer_id", "train", "tune"):
        assert (old[key] == table[key]).all()


def test_training_sees_only_training_texts(table):
    from experiments import tiny_core

    data, vocabulary, _ = tiny_core.training_data(table)
    used = {tuple(data["numbers"][row]) for level in range(3) for row in data["rows"][level][: data["count"][level]]}
    train = [text for text, is_train in zip(table["texts"], table["train"]) if is_train]
    assert used == {tuple(row) for row in core.encode_words(train, vocabulary, tiny_core.TRAIN_LENGTH)}
    assert data["count"].sum() == len(train) and not (table["train"] & table["tune"]).any()
    assert set(table["split"][table["train"]]) == {"train"} and set(table["split"][table["tune"]]) == {"train", "tune"}
    # Right answers belong to the texts.
    for row in (0, 5000, 20000):
        text = np.flatnonzero(table["train"])[row]
        assert table["answers"][data["answer_id"][row]] == table["cards"][table["card"][text]]["answer"]


def test_every_text_fits(table):
    from experiments import tiny_core

    vocabulary = tiny_core.training_data(table)[1]
    core.encode_words(table["texts"], vocabulary, tiny_core.FULL_LENGTH)


def test_all_arms_start_from_the_same_encoder(table):
    from experiments import tiny_core

    class Seen(Exception):
        pass

    def first_look(arm):
        """The parameters at step 0 of a real training call, then stop."""
        def watch(seed, step, params, losses):
            seen.append(params)
            raise Seen

        seen = []
        with pytest.raises(Seen):
            tiny_core.train_seeds(tiny_core.config_of(arm), [0], watch)
        return eqx.tree_at(lambda p: p.head, seen[0], None)  # the head of the control has another size

    starts = [jax.tree.leaves(first_look(arm)) for arm in core.ARMS]
    for other in starts[1:]:
        assert all((a == b).all() for a, b in zip(starts[0], other, strict=True))


def fake_runs(arm_score, j07_score=0.5, lazy=0.6):
    """Five seeds in which every cell has the same scores. `arm_score` is a list of five."""
    from experiments import tiny_core as script

    cells = [*script.j07.BARS, script.NO_LEANER]
    runs = []
    for score in arm_score:
        scores = {f"{arm}, trained, K=4": score if arm == "mse" else 0.1 for arm in [*script.TEACHER_ARMS, script.CONTROL]}
        scores |= {"J07 step": j07_score, "J07 toddler": 0.2}
        runs.append({"runs": {arm: {"config": {"thinking": 4}} for arm in [*script.TEACHER_ARMS, script.CONTROL]},
                     "scores": {name: {cell: {"top1": s} for cell in cells} for name, s in scores.items()},
                     "lazy": {cell: dict.fromkeys(players, lazy) for cell, players in script.j07.BARS.items()}})
    return runs


def test_kill_rule_can_pass_and_fail():
    from experiments.tiny_core import decide

    good = [0.90, 0.91, 0.92, 0.90, 0.91]
    assert decide(fake_runs(good))["kill rule passed"]
    assert len(decide(fake_runs(good))["cells passed"]) == 3
    assert not decide(fake_runs(good, lazy=0.95))["kill rule passed"]  # above J07 is not enough
    assert not decide(fake_runs(good, j07_score=0.95))["kill rule passed"]
    assert not decide(fake_runs([0.55, 0.95, 0.5, 0.9, 0.62]))["kill rule passed"]  # the interval includes zero


def test_the_bar_is_the_strongest_lazy_player():
    from experiments.tiny_core import decide, j07

    runs = fake_runs([0.90, 0.91, 0.92, 0.90, 0.91])
    for run in runs:
        for cell, players in j07.BARS.items():
            run["lazy"][cell] = {player: 0.95 if i == 0 else 0.1 for i, player in enumerate(players)}
    result = decide(runs)
    assert not result["kill rule passed"]
    assert all(one["bar"] == pytest.approx(0.95) for one in result["cells"].values())


def test_wording_details_name_the_mistake():
    from experiments.tiny_core import wording_details

    answers = ["ball", "cat", "left", "right"]
    cards = [
        {"level": 2, "split": "test_wording", "recipe": ((("ball", "left", "cat"),), ("on", "left")), "answer": "ball"},
        {"level": 3, "split": "test_wording", "recipe": ((), ("where", "ball", "cat")), "answer": "left"},
    ]
    card, wording = np.array([0, 0, 1, 1, 1, 1]), np.array([4, 4, 5, 5, 5, 5])
    result = wording_details(cards, card, wording, np.array([1, 0, 3, 0, 2, 2]), np.array([0, 0, 2, 2, 2, 2]), answers)
    assert result["2 on | wording 4"] == {"texts": 2, "right": 0.5, "the other object": 0.5}
    assert result["3 | wording 5"] == {"texts": 4, "right": 0.5, "the opposite side": 0.25, "an object": 0.25}
