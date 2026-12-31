"""The scaled core: the contract of core.py with width, depth, state and predictor passes from a config.

    tokens (or a picture vector) -> [encoder: a transformer of `depth` blocks] -> state -> [predictor: one block, K passes] -> [head] -> the teacher's space

Arms, losses and target scale are those of `jepa_play/core.py`; this module makes the sizes config-driven and
adds the picture input: a picture vector takes the first place of the sequence, in place of the start word, and
caption words follow it (tree node G5). The predictor is one block used K times, so K costs time, not
parameters (idea 13).

The word table has a fixed number of slots, like core.py's WORD_SLOTS: any corpus that fits gives the same
shapes, so parameter counts do not depend on the corpus. The presets s16m, s64m and s250m land within 5
percent of their names at the nominal slots and teacher dim; `param_count` gives the exact number of a config.
"""
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from jepa_play.core import info_nce, mse, scaled_targets
from jepa_play.sigreg import sigreg

ARMS = ("mse", "sigreg", "infonce", "classes")
PAD, BOS, UNK = 0, 1, 3  # the word table of SPEC-corpus v0
SLOTS = 2048  # word-table slots, fixed: 0 pad, 1 bos, 2 eos, 3 unk, then the corpus words. A bigger corpus does not fit.
NOMINAL_DIM = 768  # the teacher space the presets are tuned for

# width, depth, heads, state, at the nominal slots and dim:
# s16m 15,879,168 (-0.76 %), s64m 63,936,384 (-0.10 %), s250m 251,017,472 (+0.41 %).
PRESETS = {
    "s16m": {"width": 384, "depth": 7, "heads": 6, "state": 640},
    "s64m": {"width": 576, "depth": 15, "heads": 6, "state": 640},
    "s250m": {"width": 1024, "depth": 19, "heads": 8, "state": 1280},
}
SUGGESTED_BATCH = {"s16m": 64, "s64m": 32, "s250m": 16}  # where the smoke runs fit a 24 GB card; a fit may pick otherwise


@dataclass(frozen=True)
class Config:
    arm: str = "mse"
    width: int = 384
    depth: int = 7
    heads: int = 6
    state: int = 640
    thinking: int = 4  # K, predictor passes in training; weights shared over the passes
    vocab: int = SLOTS
    dim: int = NOMINAL_DIM
    outputs: int = NOMINAL_DIM  # the teacher dim for the teacher arms; the number of answers for classes
    dropout: float = 0.1
    rate: float = 1e-3
    steps: int = 40_000
    weight_decay: float = 0.05
    sigreg_weight: float = 0.02  # as chosen in J08, without the batch-size factor (see sigreg.py)
    temperature: float = 0.1
    bf16: bool = True  # mixed precision; False is the FP32 reference


def preset_config(name, **changes):
    """The config of one preset, with any field replaced."""
    return Config(**{**PRESETS[name], **changes})


def param_count(config):
    """The exact number of trained numbers. The formula and the built model agree, a test checks that."""
    w, s, d, o, v = config.width, config.state, config.depth, config.outputs, config.vocab
    blocks = d * (12 * w * w + 10 * w)  # weights, then norms (4w) and biases (6w); qkv has no bias
    return (v * w + w + blocks + 2 * w + w * s + s + 2 * config.dim + config.dim * w + w
            + 4 * s * s + 5 * s + 2 * s + s * o + o)  # to_state, picture, predictor, head


# --- words ---


def _rotate(x):
    """Rotary positions, x [length, heads, d]. Only distances matter, so longer texts than in training are possible."""
    length, _, d = x.shape
    speed = 1000.0 ** (-jnp.arange(0, d, 2) / d)
    angle = jnp.arange(length)[:, None, None] * speed  # positions in FP32, only the terms take the dtype of x
    cos, sin = jnp.cos(angle).astype(x.dtype), jnp.sin(angle).astype(x.dtype)
    a, b = x[..., ::2], x[..., 1::2]
    return jnp.concatenate([a * cos - b * sin, a * sin + b * cos], -1)


class Block(eqx.Module):
    """The transformer block of core.py, kept as it is: rotary attention, then a wide MLP."""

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
        scores = jnp.einsum("qhd,khd->hqk", _rotate(q), _rotate(k)) / float(np.sqrt(width // self.heads))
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
    pic_norm: eqx.nn.LayerNorm
    pic_proj: eqx.nn.Linear
    step_norm: eqx.nn.LayerNorm
    step_up: eqx.nn.Linear
    step_down: eqx.nn.Linear
    head_norm: eqx.nn.LayerNorm
    head: eqx.nn.Linear

    def __init__(self, config, key):
        keys = jax.random.split(key, 7 + config.depth)
        w, s = config.width, config.state
        self.words = jax.random.normal(keys[0], (config.vocab, w))
        self.start = jax.random.normal(keys[1], (w,))
        self.blocks = [Block(w, config.heads, config.dropout, k) for k in keys[7:]]
        self.norm, self.to_state = eqx.nn.LayerNorm(w), eqx.nn.Linear(w, s, key=keys[2])
        self.pic_norm, self.pic_proj = eqx.nn.LayerNorm(config.dim), eqx.nn.Linear(config.dim, w, key=keys[3])
        self.step_norm = eqx.nn.LayerNorm(s)
        self.step_up, self.step_down = eqx.nn.Linear(s, 2 * s, key=keys[4]), eqx.nn.Linear(2 * s, s, key=keys[5])
        self.head_norm, self.head = eqx.nn.LayerNorm(s), eqx.nn.Linear(s, config.outputs, key=keys[6])

    def encode(self, tokens, picture, is_picture, key=None):
        """One question -> state. `tokens` [L] word numbers; `picture` [dim], zeros for a text question; `is_picture`
        False there. The picture vector takes the first place of the sequence, the caption words follow it."""
        keys = [None] * len(self.blocks) if key is None else jax.random.split(key, len(self.blocks))
        # Pad, bos and an unknown word are empty places: their own vectors would never be trained.
        x = self.words[tokens] * ((tokens != PAD) & (tokens != BOS) & (tokens != UNK))[:, None]
        # The picture takes the dtype of the weights: one FP32 input would promote the whole sequence.
        picture = picture.astype(self.words.dtype)
        first = jnp.where(is_picture, self.pic_proj(self.pic_norm(picture)), self.start)
        x = jnp.concatenate([first[None], x])
        real = jnp.concatenate([jnp.ones(1, bool), tokens != PAD])
        for block, one in zip(self.blocks, keys):
            x = block(x, real, one)
        return self.to_state(self.norm(x[0]))

    def think(self, state, steps):
        """All states after 1, 2, ... `steps` predictor passes, [steps, state]. The same block every time."""
        def step(s, _):
            s = s + self.step_down(jax.nn.gelu(self.step_up(self.step_norm(s))))
            return s, s

        return jax.lax.scan(step, state, None, length=steps)[1]

    def answer(self, state):
        return self.head(self.head_norm(state))


def count_parameters(model):
    return sum(x.size for x in jax.tree.leaves(eqx.filter(model, eqx.is_inexact_array)))


# --- losses ---


def loss_of(model, config, batch, key):
    """batch: tokens [B, L], pictures [B, dim], is_picture [B], answer_id [B], targets [answers, dim]."""
    drop_key, line_key = jax.random.split(key)
    if config.dropout > 0:
        keys = jax.random.split(drop_key, len(batch["tokens"]))
        states = jax.vmap(model.encode)(batch["tokens"], batch["pictures"], batch["is_picture"], keys)
    else:
        states = jax.vmap(model.encode)(batch["tokens"], batch["pictures"], batch["is_picture"])
    guess = jax.vmap(lambda z: model.answer(model.think(z, config.thinking)[-1]))(states)
    # The core ends here. The losses are accumulations and run in FP32, their matrix products included.
    guess, states = guess.astype(jnp.float32), states.astype(jnp.float32)
    if config.arm == "classes":
        return optax.softmax_cross_entropy_with_integer_labels(guess, batch["answer_id"]).mean()
    if config.arm == "infonce":
        return info_nce(guess, batch["targets"][batch["answer_id"]], batch["answer_id"], config.temperature)
    loss = mse(guess, batch["targets"][batch["answer_id"]])
    return loss + config.sigreg_weight * sigreg(states, line_key) if config.arm == "sigreg" else loss


# --- precision ---


def cast_for_compute(params, bf16=True):
    """The forward of mixed precision: every trained number computes in BF16, the master weights stay FP32.
    The core's inputs and rotary terms follow the weights' dtype (Core.encode, _rotate); the losses run in FP32.

    Everything is cast, norms and biases too: JAX promotes BF16 against FP32 to FP32, so a partly cast model
    would quietly run its matrix products in FP32. The gradients come back through the cast, so their values
    carry BF16 precision; the weights, the optimizer state and every accumulation stay FP32. bf16=False is the
    FP32 reference."""
    if not bf16:
        return params
    return jax.tree.map(lambda x: x.astype(jnp.bfloat16) if eqx.is_inexact_array(x) else x, params)


# --- training ---


def make_optimizer(config):
    schedule = optax.warmup_cosine_decay_schedule(0.0, config.rate, max(config.steps // 20, 1), config.steps)

    def matrices(params):
        return jax.tree.map(lambda x: x.ndim >= 2, params)

    return optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=config.weight_decay, mask=matrices))


def start(config, key):
    """(parameters, optimizer state)."""
    params = eqx.filter(Core(config, key), eqx.is_inexact_array)
    return params, make_optimizer(config).init(params)


def with_parameters(config, params):
    """The model that has these parameters."""
    empty = eqx.filter_eval_shape(Core, config, jax.random.key(0))
    return eqx.combine(params, eqx.filter(empty, lambda x: not isinstance(x, jax.ShapeDtypeStruct)))


def train_part(params, state, batch_data, key, first, config, steps, batch_size):
    """`steps` training steps from step number `first`, in one scan.

    batch_data: tokens [N, L], pictures [N, dim], is_picture [N], answer_id [N], targets [answers, dim], n [1].
    Step i always uses the same random numbers, however the run is cut, so a killed run continues exactly.
    Returns (params, state, loss of every step).
    """
    optimizer = make_optimizer(config)

    def draw(rows_key):
        return jax.random.randint(rows_key, (batch_size,), 0, batch_data["n"][0])

    def one(carry, i):
        params, state = carry
        batch_key, loss_key = jax.random.split(jax.random.fold_in(key, i))
        rows = draw(batch_key)

        def loss_fn(p):
            model = with_parameters(config, cast_for_compute(p, config.bf16))
            return loss_of(model, config, {"tokens": batch_data["tokens"][rows], "pictures": batch_data["pictures"][rows],
                                           "is_picture": batch_data["is_picture"][rows], "answer_id": batch_data["answer_id"][rows],
                                           "targets": batch_data["targets"]}, loss_key)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, state = optimizer.update(grads, state, params)
        return (optax.apply_updates(params, updates), state), loss

    (params, state), losses = jax.lax.scan(one, (params, state), first + jnp.arange(steps))
    return params, state, losses


# --- using the trained core ---


@eqx.filter_jit
def _forward(model, tokens, pictures, is_picture, thinking):
    states = jax.vmap(model.encode)(tokens, pictures, is_picture)
    answers = jax.vmap(lambda z: model.answer(model.think(z, thinking)[-1]))(states)
    return states.astype(jnp.float32), answers.astype(jnp.float32)


def run(model, tokens, pictures, is_picture, thinking, chunk=512):
    """No dropout. (states [N, state], answers [N, outputs]) as numpy. One compile per shape."""
    tokens, pictures, is_picture = np.asarray(tokens), np.asarray(pictures), np.asarray(is_picture)
    slots = model.words.shape[0]
    if tokens.size and (tokens.min() < 0 or tokens.max() >= slots):
        raise ValueError(f"a token is outside the word table of {slots} slots")  # JAX indexing would clamp it silently
    states, answers = [], []
    for i in range(0, len(tokens), chunk):
        take = slice(i, min(i + chunk, len(tokens)))
        fill = chunk - (take.stop - take.start)
        filled = (
            np.concatenate([tokens[take], np.zeros((fill,) + tokens.shape[1:], tokens.dtype)]),
            np.concatenate([pictures[take], np.zeros((fill,) + pictures.shape[1:], pictures.dtype)]),
            np.concatenate([is_picture[take], np.zeros(fill, is_picture.dtype)]),
        )
        s, a = _forward(model, *(jnp.asarray(x) for x in filled), thinking)
        states.append(np.asarray(s)[: take.stop - take.start])
        answers.append(np.asarray(a)[: take.stop - take.start])
    return np.concatenate(states), np.concatenate(answers)


def effective_rank(vectors):
    """exp(entropy) of the shares of the variance directions: 1 if all vectors lie on a line, d for a round cloud."""
    centred = np.asarray(vectors, float) - np.mean(vectors, 0, dtype=float)
    values = np.linalg.eigvalsh(centred.T @ centred).clip(0)
    if values.sum() == 0:
        return 0.0
    share = values / values.sum()
    return float(np.exp(-(share[share > 0] * np.log(share[share > 0])).sum()))
