import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jepa_play.cards.shapes import OBJECTS
from jepa_play.cards.sides import SIDES, make_cards
from jepa_play.mouth import (SIZE, TEXT_LENGTH, WORDS, Mouth, PictureChecker, count_parameters, draw_scene, loss_fn,
                             read_words, speak, train_mouth, true_words)

PAIRS = np.array([(o, s) for o in range(len(OBJECTS)) for s in range(len(SIDES))])


@pytest.fixture(scope="module")
def checker():
    return PictureChecker()


def fake_vectors(pairs, width=64, seed=0):
    """One random direction per object and per side, added up."""
    rng = np.random.default_rng(seed)
    objects, sides = rng.normal(size=(len(OBJECTS), width)), rng.normal(size=(len(SIDES), width))
    return (objects[pairs[:, 0]] + sides[pairs[:, 1]]).astype(np.float32)


# --- the checker ---


def test_checker_reads_every_drawing_the_mouth_should_make(checker):
    read, overlap = checker([draw_scene(o, s) for o, s in PAIRS])
    assert (read == PAIRS).all() and overlap.min() == 1


@pytest.mark.parametrize("seed", [0, 1])
def test_checker_reads_true_cards_at_other_places_and_sizes(checker, seed):
    cards = make_cards(seed, sizes=(SIZE,))
    read, _ = checker(cards["pictures"][SIZE] > 127)
    assert (read == np.stack([cards["picture_object"], cards["picture_side"]], 1)).all()


def test_checker_reads_nothing_from_blank_white_noise_middle_or_two_places(checker):
    noise = np.random.default_rng(0).random((20, SIZE, SIZE)) < 0.06
    middle = [draw_scene(o, 0, distance=0.0) for o in range(len(OBJECTS))]
    two_places = [np.maximum(draw_scene(o, 0), draw_scene(o, 1)) for o in range(len(OBJECTS))]
    for pictures in (np.zeros((1, SIZE, SIZE)), np.ones((1, SIZE, SIZE)), noise, middle, two_places):
        assert (checker(pictures)[0] == -1).all()


def test_read_words():
    for o, s in PAIRS:
        assert read_words(true_words(o, s)) == (o, s)
    ids = [WORDS.index(w) for w in ["a", "star", "ball", "the", "left"]]
    assert read_words(ids) == (-1, SIDES.index("left"))  # two objects is no answer
    assert read_words([WORDS.index("a")] * TEXT_LENGTH) == (-1, -1)


# --- the mouth ---


def test_small_and_right_shapes():
    vectors = fake_vectors(PAIRS, width=768)
    mouth = Mouth(vectors, jax.random.key(0))
    assert count_parameters(mouth) < 2_000_000
    words, pictures = speak(mouth, vectors[:3])
    assert words.shape == (3, TEXT_LENGTH) and pictures.shape == (3, SIZE, SIZE)
    assert set(np.unique(pictures)) <= {0, 1}


def test_no_gradient_reaches_the_vector_but_the_mouth_gets_one():
    vectors = jnp.asarray(fake_vectors(PAIRS[:4]))
    words = jnp.asarray(np.stack([true_words(o, s) for o, s in PAIRS[:4]]))
    pictures = jnp.asarray(np.stack([draw_scene(o, s) for o, s in PAIRS[:4]]))
    mouth = Mouth(vectors, jax.random.key(0))
    assert (jax.grad(lambda v: loss_fn(mouth, v, words, pictures))(vectors) == 0).all()
    grads = eqx.filter_grad(loss_fn)(mouth, vectors, words, pictures)
    for part in (grads.to_words, grads.to_stamp, grads.to_place):
        assert jnp.abs(part.weight).max() > 0


def test_overfits_32_cards_and_same_seed_gives_same_mouth(checker):
    pairs = np.random.default_rng(0).permutation(PAIRS)[:32]
    vectors = fake_vectors(pairs, width=256)
    mouth, losses = train_mouth(vectors, pairs[:, 0], pairs[:, 1], seed=0)
    words, pictures = speak(mouth, vectors)
    assert losses[-1] < 0.01 * losses[0]
    assert ([read_words(w) for w in words] == pairs).all()
    assert (pictures == np.stack([draw_scene(o, s) for o, s in pairs])).all()

    again, _ = train_mouth(vectors, pairs[:, 0], pairs[:, 1], seed=0)
    assert all((a == b).all() for a, b in zip(jax.tree.leaves(mouth), jax.tree.leaves(again)))

    # A vector without a card in it: one fixed answer, so at most 1 card in 32.
    for empty in (np.zeros_like(vectors[:1]), vectors.mean(0, keepdims=True)):
        words, pictures = speak(mouth, empty)
        assert (np.array(read_words(words[0])) == pairs).all(1).sum() <= 1
        assert (checker(pictures)[0] == pairs).all(1).sum() <= 1
