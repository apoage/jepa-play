"""The tiny core: question text -> state -> predictor, K steps -> head -> the teacher's vector of the answer.

    words -> [encoder: small transformer] -> state z -> [predictor: the same block K times] -> [head] -> 768 numbers

The teacher is frozen: it only supplies the answer vectors. The core has its own words and never sees a teacher vector of a question.

Arms, all with the same encoder and predictor:
  mse       squared error to the answer vector
  sigreg    the same, plus SIGReg on the state z (not on the output of the head, or the two losses fight)
  infonce   pick the right answer vector among those of the batch; repeated answers are masked
  classes   the control: plain cross-entropy on the answer's number. No teacher at all, the head has one output per answer.

Target scale: answer vectors minus the average training answer, times one number, so that the average squared entry is 1.
Always answering with the average then costs about 1 in `mse`.
"""
import re
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from jepa_play.sigreg import sigreg

ARMS = ("mse", "sigreg", "infonce", "classes")
PAD, UNKNOWN = 0, 1
WORD_SLOTS = 192  # more than any seed needs, so that models of all seeds have the same shape


@dataclass(frozen=True)
class Config:
    arm: str = "mse"
    rate: float = 1e-3
    steps: int = 6000
    width: int = 128
    layers: int = 4
    heads: int = 4
    state: int = 256
    thinking: int = 4  # K, predictor steps in training
    dropout: float = 0.1
    weight_decay: float = 0.05
    batch: tuple = (32, 112, 112)  # texts of level 1, 2, 3 in every batch
    sigreg_weight: float = 1.0  # without the batch-size factor, see sigreg.py. Reference weight = this / 256
    temperature: float = 0.1  # infonce
    outputs: int = 768


# --- words ---


def split_words(text):
    """Words and punctuation marks, in order."""
    return re.findall(r"[a-z]+|[^a-z\s]", text)


def make_vocabulary(train_texts):
    words = sorted({word for text in train_texts for word in split_words(text)})
    if len(words) + 2 > WORD_SLOTS:
        raise ValueError(f"{len(words)} words do not fit in {WORD_SLOTS} slots")
    return {word: i + 2 for i, word in enumerate(words)}


def encode_words(texts, vocabulary, length):
    """[texts, length] word numbers. Words not seen in training become UNKNOWN."""
    rows = np.full((len(texts), length), PAD, np.int32)
    for row, text in enumerate(texts):
        numbers = [vocabulary.get(word, UNKNOWN) for word in split_words(text)]
        if len(numbers) > length:
            raise ValueError(f"{len(numbers)} words, room for {length}: {text!r}")
        rows[row, : len(numbers)] = numbers
    return rows


# --- model ---


def _rotate(x):
    """Rotary positions, x [length, heads, d]. Only distances matter, so longer texts than in training are possible."""
    length, _, d = x.shape
    speed = 1000.0 ** (-jnp.arange(0, d, 2) / d)
    angle = jnp.arange(length)[:, None, None] * speed
    a, b = x[..., ::2], x[..., 1::2]
    return jnp.concatenate([a * jnp.cos(angle) - b * jnp.sin(angle), a * jnp.sin(angle) + b * jnp.cos(angle)], -1)


class Block(eqx.Module):
    norm_1: eqx.nn.LayerNorm
    norm_2: eqx.nn.LayerNorm
    to_qkv: eqx.nn.Linear
    out: eqx.nn.Linear
    up: eqx.nn.Linear
    down: eqx.nn.Linear
    dropout: eqx.nn.Dropout
    heads: int = eqx.field(static=True)

    def __init__(self, width, heads, dropout, key):
        keys = jax.random.split(key, 4)
        self.norm_1, self.norm_2 = eqx.nn.LayerNorm(width), eqx.nn.LayerNorm(width)
        self.to_qkv = eqx.nn.Linear(width, 3 * width, use_bias=False, key=keys[0])
        self.out = eqx.nn.Linear(width, width, key=keys[1])
        self.up, self.down = eqx.nn.Linear(width, 4 * width, key=keys[2]), eqx.nn.Linear(4 * width, width, key=keys[3])
        self.dropout, self.heads = eqx.nn.Dropout(dropout), heads

    def __call__(self, x, real, key):
        """x [length, width]; real [length] is False on padding."""
        key_1, key_2 = (None, None) if key is None else jax.random.split(key)
        length, width = x.shape
        q, k, v = jnp.split(jax.vmap(self.to_qkv)(jax.vmap(self.norm_1)(x)).reshape(length, self.heads, -1), 3, -1)
        scores = jnp.einsum("qhd,khd->hqk", _rotate(q), _rotate(k)) / np.sqrt(width // self.heads)
        weights = jax.nn.softmax(jnp.where(real, scores, -1e9), -1)
        seen = jnp.einsum("hqk,khd->qhd", weights, v).reshape(length, width)
        x = x + self.dropout(jax.vmap(self.out)(seen), key=key_1, inference=key is None)
        hidden = jax.nn.gelu(jax.vmap(self.up)(jax.vmap(self.norm_2)(x)))
        return x + self.dropout(jax.vmap(self.down)(hidden), key=key_2, inference=key is None)


class Core(eqx.Module):
    words: jax.Array
    start: jax.Array
    blocks: list
    norm: eqx.nn.LayerNorm
    to_state: eqx.nn.Linear
    step_norm: eqx.nn.LayerNorm
    step_up: eqx.nn.Linear
    step_down: eqx.nn.Linear
    head_norm: eqx.nn.LayerNorm
    head: eqx.nn.Linear

    def __init__(self, config, key):
        keys = jax.random.split(key, 6 + config.layers)
        width, state = config.width, config.state
        self.words = jax.random.normal(keys[0], (WORD_SLOTS, width))
        self.start = jax.random.normal(keys[1], (width,))
        self.blocks = [Block(width, config.heads, config.dropout, k) for k in keys[6:]]
        self.norm, self.to_state = eqx.nn.LayerNorm(width), eqx.nn.Linear(width, state, key=keys[2])
        self.step_norm = eqx.nn.LayerNorm(state)
        self.step_up = eqx.nn.Linear(state, 2 * state, key=keys[3])
        self.step_down = eqx.nn.Linear(2 * state, state, key=keys[4])
        self.head_norm, self.head = eqx.nn.LayerNorm(state), eqx.nn.Linear(state, config.outputs, key=keys[5])

    def encode(self, numbers, key=None):
        """Word numbers of one text -> state. With a key, dropout is on."""
        keys = [None] * len(self.blocks) if key is None else jax.random.split(key, len(self.blocks))
        # An unknown word is an empty place: its own vector would never be trained.
        x = self.words[numbers] * (numbers > UNKNOWN)[:, None]
        x = jnp.concatenate([self.start[None], x])
        real = jnp.concatenate([jnp.ones(1, bool), numbers != PAD])
        for block, one in zip(self.blocks, keys):
            x = block(x, real, one)
        return self.to_state(self.norm(x[0]))

    def think(self, state, steps):
        """All states after 1, 2, ... `steps` predictor steps, [steps, state]. The same block every time."""
        def step(s, _):
            s = s + self.step_down(jax.nn.gelu(self.step_up(self.step_norm(s))))
            return s, s
        return jax.lax.scan(step, state, None, length=steps)[1]

    def answer(self, state):
        return self.head(self.head_norm(state))


def count_parameters(model):
    return sum(x.size for x in jax.tree.leaves(eqx.filter(model, eqx.is_inexact_array)))


# --- losses ---


def mse(guess, target):
    return ((guess - target) ** 2).mean()


def info_nce(guess, target, answer_id, temperature):
    """Each guess must be closer to its own target than to the other answers in the batch.

    Another row with the same answer is no wrong answer, so it is left out. An answer that is in the batch ten times counts
    ten times as a wrong answer for the others.
    """
    def unit(x):
        return x / jnp.maximum(jnp.linalg.norm(x, axis=1, keepdims=True), 1e-6)

    scores = unit(guess) @ unit(target).T / temperature
    own = jnp.eye(len(guess), dtype=bool)
    repeated = (answer_id[:, None] == answer_id[None]) & ~own
    return -jnp.diag(jax.nn.log_softmax(jnp.where(repeated, -jnp.inf, scores), axis=1)).mean()


def loss_of(model, config, numbers, target, answer_id, key):
    drop_key, line_key = jax.random.split(key)
    keys = jax.random.split(drop_key, len(numbers)) if config.dropout > 0 else None
    state = jax.vmap(model.encode)(numbers, keys) if keys is not None else jax.vmap(model.encode)(numbers)
    guess = jax.vmap(lambda z: model.answer(model.think(z, config.thinking)[-1]))(state)
    if config.arm == "classes":
        return optax.softmax_cross_entropy_with_integer_labels(guess, answer_id).mean()
    if config.arm == "infonce":
        return info_nce(guess, target, answer_id, config.temperature)
    loss = mse(guess, target)
    return loss + config.sigreg_weight * sigreg(state, line_key) if config.arm == "sigreg" else loss


# --- training ---


def scaled_targets(answer_vectors, mean):
    """(targets, scale): targets = (vectors - mean) * scale, average squared entry 1 over the different answers."""
    centred = np.asarray(answer_vectors, float) - mean
    scale = 1 / np.sqrt((centred**2).mean())
    return (centred * scale).astype(np.float32), float(scale)


def make_optimizer(config):
    schedule = optax.warmup_cosine_decay_schedule(0.0, config.rate, max(config.steps // 20, 1), config.steps)

    def matrices(params):
        return jax.tree.map(lambda x: x.ndim >= 2, params)

    return optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=config.weight_decay, mask=matrices))


def start(config, key):
    """(parameters, optimizer state). Can be used inside vmap over keys."""
    params = eqx.filter(Core(config, key), eqx.is_inexact_array)
    return params, make_optimizer(config).init(params)


def with_parameters(config, params):
    """The model that has these parameters."""
    empty = eqx.filter_eval_shape(Core, config, jax.random.key(0))
    return eqx.combine(params, eqx.filter(empty, lambda x: not isinstance(x, jax.ShapeDtypeStruct)))


def draw_batch(data, config, key):
    """Row numbers: a fixed number of texts per level, each text equally likely within its level."""
    keys = jax.random.split(key, len(config.batch))
    rows = []
    for level, size in enumerate(config.batch):
        place = jax.random.randint(keys[level], (size,), 0, data["count"][level])
        rows.append(data["rows"][level][place])
    return jnp.concatenate(rows)


def train_part(params, state, data, key, first, config, steps):
    """`steps` training steps from step number `first`. Step i always uses the same random numbers, however the run is cut.

    data: numbers [texts, length], answer_id [texts], targets [answers, d], rows [3, most], count [3].
    Returns (params, state, loss of every step). No Python inside, so it can be put in jit and vmap.
    """
    optimizer = make_optimizer(config)

    def one(carry, i):
        params, state = carry
        batch_key, loss_key = jax.random.split(jax.random.fold_in(key, i))
        rows = draw_batch(data, config, batch_key)
        answer_id = data["answer_id"][rows]

        def loss_fn(p):
            return loss_of(with_parameters(config, p), config, data["numbers"][rows], data["targets"][answer_id], answer_id, loss_key)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, state = optimizer.update(grads, state, params)
        return (optax.apply_updates(params, updates), state), loss

    (params, state), losses = jax.lax.scan(one, (params, state), first + jnp.arange(steps))
    return params, state, losses


# --- using the trained core ---


@eqx.filter_jit
def _outputs(model, numbers, steps):
    def one(text):
        z = model.encode(text)
        return z, jax.vmap(model.answer)(model.think(z, max(steps))[jnp.array(steps) - 1])
    return jax.vmap(one)(numbers)


def run_core(model, numbers, steps, chunk=1024):
    """No dropout. Returns (states [texts, state], {K: output [texts, d]}) for the K in `steps`."""
    states, outputs = [], []
    for i in range(0, len(numbers), chunk):
        part = numbers[i : i + chunk]
        filled = np.concatenate([part, np.zeros((chunk - len(part), part.shape[1]), part.dtype)])  # one shape, one compile
        z, out = _outputs(model, filled, tuple(steps))
        states.append(np.asarray(z)[: len(part)])
        outputs.append(np.asarray(out)[: len(part)])
    outputs = np.concatenate(outputs)
    return np.concatenate(states), {k: outputs[:, i] for i, k in enumerate(steps)}


def effective_rank(vectors):
    """exp(entropy) of the shares of the variance directions: 1 if all vectors lie on a line, d for a round cloud."""
    centred = np.asarray(vectors, float) - np.mean(vectors, 0, dtype=float)
    values = np.linalg.eigvalsh(centred.T @ centred).clip(0)
    if values.sum() == 0:
        return 0.0
    share = values / values.sum()
    return float(np.exp(-(share[share > 0] * np.log(share[share > 0])).sum()))
