"""The core of core.py, but every word comes in as a fixed vector, and the answer goes out into the same space.

    word -> its fixed vector -> [one trained linear map, shared by all words] -> the encoder, predictor and head of core.py

A word that never occurred in training still has a vector, so the core can read it, and it can be an answer.
Trick: in the parameters the leaf `words` holds the linear map [d, width]. Before use it is turned into the
ordinary word table (fixed vectors @ map), so everything else in core.py works unchanged.
"""
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from jepa_play import core

FIRST = 2  # word number of the first name; 0 and 1 are padding and unknown, see core.py


# --- fixed vectors, one row per name, all of length 1 ---


def random_like(vectors, rng, rounds=200):
    """Gaussian rows with the mean and covariance of `vectors`, all of length 1 as those are.

    The Gaussian draw is whitened first, so mean and covariance are met exactly and not only on average. Setting the
    lengths to 1 then moves them a little, so both steps are repeated.
    """
    vectors = np.asarray(vectors, float)
    n, mean = len(vectors), vectors.mean(0)
    noise = rng.normal(size=(n, n))
    noise[:, 0] = 1  # the first direction is "all rows alike"; the others are then at right angles to it
    turn = np.linalg.qr(noise)[0][:, 1:] * rng.choice([-1, 1], n - 1)  # qr alone fixes the signs, which keeps a trace of the old rows
    other = np.linalg.qr(np.column_stack([np.ones(n), np.eye(n)[:, 1:]]))[0][:, 1:]
    drawn = turn @ (other.T @ (vectors - mean)) + mean
    for _ in range(rounds):
        drawn /= np.linalg.norm(drawn, axis=1, keepdims=True)
        drawn += mean - drawn.mean(0)
    return drawn / np.linalg.norm(drawn, axis=1, keepdims=True)


def deal_wrong(vectors, rows, rng):
    """The vectors of `rows` dealt out again among these rows, so that none keeps its own."""
    rows = np.asarray(rows)
    while True:
        new = rng.permutation(len(rows))
        if (new != np.arange(len(rows))).all():
            break
    dealt = np.array(vectors)
    dealt[rows] = np.asarray(vectors)[rows[new]]
    return dealt


def _centred(vectors, known):
    """Minus the mean of the known rows, times one number: average squared entry 1 over the known rows."""
    moved = vectors - vectors[known].mean(0)
    return (moved / np.sqrt((moved[known] ** 2).mean())).astype(np.float32)


def word_inputs(vectors, known):
    """[WORD_SLOTS, d], a name's row is at its position + FIRST. `known`: rows of the training words, only they set the scale."""
    if len(vectors) + FIRST > core.WORD_SLOTS:
        raise ValueError(f"{len(vectors)} names do not fit")
    table = np.zeros((core.WORD_SLOTS, vectors.shape[1]), np.float32)
    table[FIRST : FIRST + len(vectors)] = _centred(vectors, known)
    return table


def answer_targets(vectors, known):
    """One row per name. `known`: rows of the training answers."""
    return _centred(vectors, known)


# --- model and training ---


def start(config, key, d):
    """(parameters, optimizer state). Same encoder, predictor and head as core.start with this key."""
    params = eqx.filter(core.Core(config, key), eqx.is_inexact_array)
    width = config.width
    # Inputs have squared entries of 1 on average, so mapped words start at the size of core.py's own words.
    line = jax.random.normal(jax.random.fold_in(key, 7), (d, width)) / jnp.sqrt(d)
    params = eqx.tree_at(lambda p: p.words, params, line)
    return params, core.make_optimizer(config).init(params)


def as_core(config, params, inputs):
    """An ordinary Core whose word table is the fixed vectors sent through the trained map."""
    return core.with_parameters(config, eqx.tree_at(lambda p: p.words, params, inputs @ params.words))


def train_part(params, state, data, key, first, config, steps):
    """As core.train_part, with data["inputs"] = the fixed vectors. Step i always sees the same batch for the same key."""
    optimizer = core.make_optimizer(config)

    def one(carry, i):
        params, state = carry
        batch_key, loss_key = jax.random.split(jax.random.fold_in(key, i))
        rows = core.draw_batch(data, config, batch_key)
        answer_id = data["answer_id"][rows]

        def loss_fn(p):
            return core.loss_of(as_core(config, p, data["inputs"]), config, data["numbers"][rows], data["targets"][answer_id],
                                answer_id, loss_key)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, state = optimizer.update(grads, state, params)
        return (optax.apply_updates(params, updates), state), loss

    (params, state), losses = jax.lax.scan(one, (params, state), first + jnp.arange(steps))
    return params, state, losses
