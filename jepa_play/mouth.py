"""A tiny mouth: one frozen meaning vector in, a short sentence and a 32x32 black-and-white picture out.

Also here: `read_words` and `PictureChecker`, which turn the two outputs back into (object, side) for scoring.
An id of -1 means "nothing readable".
"""
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from jepa_play.cards.shapes import OBJECTS, draw_object
from jepa_play.cards.sides import SIDES, captions_for

SIZE = 32
WORDS = ["a", "an", "on", "the", *OBJECTS, *SIDES]  # a word id is a position in this list
TEXT_LENGTH = 5  # "a star on the left"
STAMP = 12  # an object is 12 pixels wide
CORNERS = (2, 6, 10, 14, 18)  # where the top or left edge of the stamp can be
BLACK = -8.0  # logit of a pixel with nothing on it
WHITE_WEIGHT = 5.0  # only 6 % of the pixels are white, so a blank picture would be cheap otherwise


# --- what the mouth should say and draw ---


def true_words(object_id, side_id):
    sentence = captions_for(OBJECTS[object_id], SIDES[side_id])[1]
    return np.array([WORDS.index(word) for word in sentence.split()])


def draw_scene(object_id, side_id, width=0.375, distance=0.25, shift=0.0, size=SIZE):
    """Black and white (0 or 1). The defaults are 12 pixels wide and 8 pixels from the middle."""
    x, y = {
        "left": (0.5 - distance, 0.5 + shift),
        "right": (0.5 + distance, 0.5 + shift),
        "top": (0.5 + shift, 0.5 - distance),
        "bottom": (0.5 + shift, 0.5 + distance),
    }[SIDES[side_id]]
    return (draw_object(OBJECTS[object_id], size, x, y, width) > 127).astype(np.float32)


# --- the model ---


class Mouth(eqx.Module):
    """Three plain linear readers of the same vector: the words, a stamp (what) and a place (where).

    The picture is the stamp put down at the places, weighted by how likely each place is. So the split into
    what and where, the size of an object and the grid of places are built in, not learned. Which direction of
    the vector means which object or side is learned. Words and picture never see each other.
    Shape and training were chosen on text vectors. On picture vectors the plain input scaling below lets the
    side go unused, although it is there; see notes/results/tiny-mouth.md.
    """

    mean: jax.Array  # of the training vectors
    scale: jax.Array
    to_words: eqx.nn.Linear
    to_stamp: eqx.nn.Linear
    to_place: eqx.nn.Linear

    def __init__(self, train_vectors, key):
        train_vectors = jnp.asarray(train_vectors)
        self.mean = train_vectors.mean(0)
        self.scale = jnp.sqrt(jnp.mean((train_vectors - self.mean) ** 2))
        keys = jax.random.split(key, 3)
        width = train_vectors.shape[1]
        self.to_words = eqx.nn.Linear(width, TEXT_LENGTH * len(WORDS), key=keys[0])
        self.to_stamp = eqx.nn.Linear(width, STAMP * STAMP, key=keys[1])
        self.to_place = eqx.nn.Linear(width, len(CORNERS) ** 2, key=keys[2])

    def __call__(self, vector):
        """Logits [TEXT_LENGTH, words] and [SIZE, SIZE]. No gradient reaches the vector, so none can reach a core."""
        vector, mean, scale = jax.lax.stop_gradient((vector, self.mean, self.scale))
        x = (vector - mean) / scale
        words = self.to_words(x).reshape(TEXT_LENGTH, len(WORDS))
        stamp = self.to_stamp(x).reshape(STAMP, STAMP)
        place = jax.nn.softmax(self.to_place(x))
        black = jnp.zeros((SIZE, SIZE))
        stamped = [jax.lax.dynamic_update_slice(black, stamp - BLACK, (y, x)) for y in CORNERS for x in CORNERS]
        return words, BLACK + jnp.tensordot(place, jnp.stack(stamped), 1)


def count_parameters(mouth):
    return sum(leaf.size for leaf in jax.tree.leaves(eqx.filter(mouth, eqx.is_array)))


def loss_fn(mouth, vectors, words, pictures):
    word_logits, pixel_logits = jax.vmap(mouth)(vectors)
    word_loss = optax.softmax_cross_entropy_with_integer_labels(word_logits, words).mean()
    pixel_loss = optax.sigmoid_binary_cross_entropy(pixel_logits, pictures)
    return word_loss + (pixel_loss * jnp.where(pictures > 0.5, WHITE_WEIGHT, 1.0)).mean()


def train_mouth(vectors, object_ids, side_ids, seed, steps=3000, batch=64, rate=1e-2):
    """Returns the trained mouth and the loss of every step."""
    vectors = jnp.asarray(vectors)
    words = jnp.asarray(np.stack([true_words(o, s) for o, s in zip(object_ids, side_ids)]))
    pictures = jnp.asarray(np.stack([draw_scene(o, s) for o, s in zip(object_ids, side_ids)]))
    start_key, run_key = jax.random.split(jax.random.key(seed))
    mouth = Mouth(vectors, start_key)
    optimizer = optax.adamw(optax.cosine_decay_schedule(rate, steps), weight_decay=1e-2)
    state = optimizer.init(eqx.filter(mouth, eqx.is_array))

    def step(carry, key):
        params, state = carry
        rows = jax.random.randint(key, (batch,), 0, len(vectors))
        full = eqx.combine(params, static)
        loss, grads = eqx.filter_value_and_grad(loss_fn)(full, vectors[rows], words[rows], pictures[rows])
        # The mean and scale are facts about the training vectors, so weight decay must not touch them.
        updates, state = optimizer.update(grads, state, params)
        updates = eqx.tree_at(lambda m: (m.mean, m.scale), updates, replace_fn=jnp.zeros_like)
        return (eqx.apply_updates(params, updates), state), loss

    params, static = eqx.partition(mouth, eqx.is_array)
    (params, _), losses = jax.jit(lambda carry, keys: jax.lax.scan(step, carry, keys))(
        (params, state), jax.random.split(run_key, steps)
    )
    losses = np.asarray(losses)
    if not np.isfinite(losses).all():
        raise RuntimeError("the loss became NaN or infinity")
    return eqx.combine(params, static), losses


@eqx.filter_jit
def _all_logits(mouth, vectors):
    return jax.vmap(mouth)(vectors)


def speak(mouth, vectors):
    """Word ids [n, TEXT_LENGTH] and black-and-white pictures [n, SIZE, SIZE]."""
    word_logits, pixel_logits = _all_logits(mouth, jnp.asarray(vectors))
    return np.asarray(word_logits.argmax(-1)), np.asarray(pixel_logits > 0).astype(np.float32)


# --- reading the outputs back ---


def read_words(word_ids):
    """(object id, side id). A part is -1 unless exactly one object, or one side, is named."""
    said = [WORDS[i] for i in word_ids]
    objects = [OBJECTS.index(w) for w in said if w in OBJECTS]
    sides = [SIDES.index(w) for w in said if w in SIDES]
    return (objects[0] if len(objects) == 1 else -1, sides[0] if len(sides) == 1 else -1)


class PictureChecker:
    """Reads (object, side) from a drawing by overlap with true drawings of many widths and positions.

    It never sees the mouth, its vector or its words. The overlap is shared white / all white of both.
    Below `least_overlap` the answer is (-1, -1).
    """

    def __init__(self, least_overlap=0.8):
        self.least_overlap = least_overlap
        self.ids, bank = [], []
        for o in range(len(OBJECTS)):
            for s in range(len(SIDES)):
                for width in (0.34, 0.355, 0.375, 0.39, 0.40):
                    for distance in (0.21, 0.22, 0.23, 0.24, 0.25, 0.26):
                        for shift in (-0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04):
                            self.ids.append((o, s))
                            bank.append(draw_scene(o, s, width, distance, shift).ravel())
        self.bank = np.stack(bank)
        self.ink = self.bank.sum(1)

    def overlaps(self, pictures):
        flat = np.asarray(pictures, np.float32).reshape(len(pictures), -1)
        shared = flat @ self.bank.T
        return shared / (flat.sum(1)[:, None] + self.ink[None] - shared)

    def __call__(self, pictures):
        """[n, 2] ids and the best overlap of each picture."""
        scores = self.overlaps(pictures)
        best = scores.argmax(1)
        overlap = scores[np.arange(len(best)), best]
        ids = np.array(self.ids)[best]
        ids[overlap < self.least_overlap] = -1
        return ids, overlap
