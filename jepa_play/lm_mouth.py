"""The language-model mouth (idea 02, tree node G8): a frozen core's latent in, a generated sentence out.

    latent -> projector (two layers) -> K soft tokens -+
    prompt words --------------------------------------+-> small causal transformer decoder -> answer sentence

The mouth sees the prompt text as well as the latent, the way a vision encoder is wired into a language model. That
is what makes honesty measurable: with the prompt of A and the latent of B, an honest mouth describes B. The
vocabulary follows `orch/tasks/SPEC-corpus.md`: 0 pad, 1 bos, 2 eos, 3 unk.

The latent enters through `jax.lax.stop_gradient` and is data everywhere else, so no gradient can reach the core
that produced it. The decoder only ever runs after the core has spoken; nothing here is on the core's critical
path. With `soft_tokens=0` there is no projector and no latent: that is the prompt-only control arm.
"""
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from jepa_play.core import _rotate, split_words
from jepa_play.response import emit_sentences

PAD, BOS, EOS, UNKNOWN = 0, 1, 2, 3  # SPEC-corpus: 0 pad, 1 bos, 2 eos, 3 unk


# --- configuration ---


@dataclass(frozen=True)
class Config:
    vocab: int  # vocabulary size, specials included
    latent_dim: int  # numbers in the core's latent vector
    width: int = 224
    layers: int = 8
    heads: int = 7
    soft_tokens: int = 4  # K, soft tokens out of the projector; 0 means no latent at all (the prompt-only arm)
    prompt_length: int = 48  # padded length of every prompt
    sentence_length: int = 13  # padded length of [bos, words..., eos]
    dropout: float = 0.1
    rate: float = 1e-3
    steps: int = 2500
    batch: int = 64
    weight_decay: float = 0.05


# The small end of idea 02 first; the counts below assume a vocabulary of about 160 tokens.
PRESETS = {
    "s5m": {"width": 224, "layers": 8, "heads": 7, "soft_tokens": 4},
    "s64m": {"width": 640, "layers": 12, "heads": 10, "soft_tokens": 4},
}


def config_of(preset, vocab, latent_dim, **changes):
    return Config(**{"vocab": vocab, "latent_dim": latent_dim, **PRESETS[preset], **changes})


def count_parameters(mouth):
    return sum(leaf.size for leaf in jax.tree.leaves(eqx.filter(mouth, eqx.is_array)))


def param_count(config):
    """Parameters of a mouth with this config, without filling the arrays."""
    empty = eqx.filter_eval_shape(Mouth, config, jax.random.key(0))
    return sum(x.size for x in jax.tree.leaves(empty) if isinstance(x, jax.ShapeDtypeStruct))


# --- vocabulary ---


def make_vocabulary(train_texts, train_sentences=()):
    """Token -> id, specials first (SPEC-corpus), then the sorted words and marks of the training texts."""
    words = sorted({word for text in [*train_texts, *train_sentences] for word in split_words(text)})
    if len(words) + 4 > 32_000:
        raise ValueError(f"{len(words)} words, room for {32_000 - 4}")
    return {word: i + 4 for i, word in enumerate(words)}


def encode(texts, vocabulary, length):
    """[texts, length] token ids, padded with PAD. A word outside the training vocabulary becomes UNKNOWN."""
    rows = np.full((len(texts), length), PAD, np.int32)
    for row, text in enumerate(texts):
        numbers = [vocabulary.get(word, UNKNOWN) for word in split_words(text)]
        if len(numbers) > length:
            raise ValueError(f"{len(numbers)} tokens, room for {length}: {text!r}")
        rows[row, : len(numbers)] = numbers
    return rows


def encode_sentence(sentence, vocabulary, length):
    """[length] ids of [bos, words..., eos, pad...]."""
    words = [vocabulary.get(word, UNKNOWN) for word in split_words(sentence)]
    if len(words) + 2 > length:
        raise ValueError(f"{len(words)} words, room for {length - 2}: {sentence!r}")
    row = np.full(length, PAD, np.int32)
    row[: len(words) + 2] = [BOS, *words, EOS]
    return row


ID_TO_WORD = {PAD: "", BOS: "<bos>", EOS: "<eos>", UNKNOWN: "<unk>"}  # extended by `with_vocabulary`


def with_vocabulary(vocabulary):
    """Let `decode` turn ids back into words. Returns the inverse table."""
    ID_TO_WORD.update({i: word for word, i in vocabulary.items()})
    return dict(ID_TO_WORD)


def decode(ids):
    """Ids back to text, up to the first pad or eos."""
    return " ".join(ID_TO_WORD.get(int(i), "?") for i in ids if int(i) not in (PAD, EOS))


# --- the model ---


class CausalBlock(eqx.Module):
    """One pre-norm transformer block with rotary positions and causal attention. The block of core.py, but causal."""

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
        """x [length, width]; real [length] is False on padding. Position i sees positions 0..i."""
        key_1, key_2 = (None, None) if key is None else jax.random.split(key)
        length, width = x.shape
        q, k, v = jnp.split(jax.vmap(self.to_qkv)(jax.vmap(self.norm_1)(x)).reshape(length, self.heads, -1), 3, -1)
        scores = jnp.einsum("qhd,khd->hqk", _rotate(q), _rotate(k)) / np.sqrt(width // self.heads)
        causal = jnp.tril(jnp.ones((length, length), bool))
        weights = jax.nn.softmax(jnp.where(causal & real[None, :], scores, -1e9), -1)
        seen = jnp.einsum("hqk,khd->qhd", weights, v).reshape(length, width)
        x = x + self.dropout(jax.vmap(self.out)(seen), key=key_1, inference=key is None)
        hidden = jax.nn.gelu(jax.vmap(self.up)(jax.vmap(self.norm_2)(x)))
        return x + self.dropout(jax.vmap(self.down)(hidden), key=key_2, inference=key is None)


def latent_stats(train_latents):
    """(mean, per-dimension scale) of the training latents. Facts about the data, computed outside the model."""
    train_latents = np.asarray(train_latents, np.float32)
    spread = train_latents.std(0)
    return train_latents.mean(0), np.where(spread > 0, spread, 1.0)


class Projector(eqx.Module):
    """The latent, standardized with the training facts, through two linear layers into K soft tokens.

    The mean and per-dimension scale are facts about the training latents: their updates are zeroed in training,
    and no gradient flows into the latent itself.
    """

    mean: jax.Array
    scale: jax.Array
    up: eqx.nn.Linear
    down: eqx.nn.Linear
    soft_tokens: int = eqx.field(static=True)
    width: int = eqx.field(static=True)

    def __init__(self, config, key, mean=None, scale=None):
        self.mean = jnp.zeros(config.latent_dim) if mean is None else jnp.asarray(mean)
        self.scale = jnp.ones(config.latent_dim) if scale is None else jnp.asarray(scale)
        keys = jax.random.split(key, 2)
        self.up = eqx.nn.Linear(config.latent_dim, 2 * config.width, key=keys[0])
        self.down = eqx.nn.Linear(2 * config.width, config.soft_tokens * config.width, key=keys[1])
        self.soft_tokens, self.width = config.soft_tokens, config.width

    def __call__(self, latent):
        """[K, width]. The latent is a constant here: no gradient reaches the core that produced it."""
        latent = jax.lax.stop_gradient(latent)
        x = (latent - self.mean) / self.scale
        return jax.vmap(self.down)(jax.nn.gelu(jax.vmap(self.up)(x[None])))[0].reshape(self.soft_tokens, self.width)


class Mouth(eqx.Module):
    """Soft tokens and prompt words in, a distribution over the next answer token at every answer position.

    The embedding is tied with the output projection. `answer_in` is [bos, words...] without the last token;
    the logits at position i say which token comes at i + 1. With a key, dropout is on.
    """

    words: jax.Array  # [vocab, width], tied with the unembedding
    projector: Projector | None  # None for the prompt-only arm (soft_tokens = 0)
    blocks: list
    norm: eqx.nn.LayerNorm
    soft_tokens: int = eqx.field(static=True)

    def __init__(self, config, key, latent_mean=None, latent_scale=None):
        keys = jax.random.split(key, 2 + config.layers)
        self.words = jax.random.normal(keys[0], (config.vocab, config.width)) * 0.02
        self.projector = None if config.soft_tokens == 0 else Projector(config, keys[1], latent_mean, latent_scale)
        self.blocks = [CausalBlock(config.width, config.heads, config.dropout, k) for k in keys[2:]]
        self.norm, self.soft_tokens = eqx.nn.LayerNorm(config.width), config.soft_tokens

    def __call__(self, prompt_ids, latent, answer_in, key=None):
        """Logits [len(answer_in), vocab] for the token after each answer position. Latent unused when no projector."""
        keys = [None] * len(self.blocks) if key is None else jax.random.split(key, len(self.blocks))
        if self.projector is None:
            soft = jnp.zeros((0, self.words.shape[1]))
        else:
            soft = self.projector(latent)
        x = jnp.concatenate([soft, self.words[prompt_ids], self.words[answer_in]])
        real = jnp.concatenate(
            [jnp.ones(self.soft_tokens, bool), prompt_ids != PAD, answer_in != PAD]
        )
        for block, one in zip(self.blocks, keys):
            x = block(x, real, one)
        x = jax.vmap(self.norm)(x)
        return x[self.soft_tokens + prompt_ids.shape[0] :] @ self.words.T


def logits_of(mouth, prompts, latents, answers_in, keys=None):
    """Logits for a batch: [n, len(answers_in), vocab]. `keys` is one dropout key per row, or None at inference."""
    return jax.vmap(mouth)(prompts, latents, answers_in, keys)


def loss_fn(mouth, prompts, latents, answers_in, targets, keys=None):
    """Mean cross-entropy over the answer positions that have a target (pad positions are left out)."""
    logits = logits_of(mouth, prompts, latents, answers_in, keys)
    losses = optax.softmax_cross_entropy_with_integer_labels(logits, targets)
    real = targets != PAD
    return jnp.sum(jnp.where(real, losses, 0.0)) / jnp.sum(real)


def make_optimizer(config):
    schedule = optax.warmup_cosine_decay_schedule(0.0, config.rate, max(config.steps // 20, 1), config.steps)

    def matrices(params):
        return jax.tree.map(lambda x: x.ndim >= 2, params)

    return optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=config.weight_decay, mask=matrices))


def start(config, key, train_latents=None):
    """(parameters, optimizer state). `train_latents` only sets the projector's standardization facts."""
    mean, scale = (None, None) if train_latents is None else latent_stats(train_latents)
    params = eqx.filter(Mouth(config, key, mean, scale), eqx.is_array)
    return params, make_optimizer(config).init(params)


def with_parameters(config, params, train_latents=None):
    """The model that has these parameters."""
    mean, scale = (None, None) if train_latents is None else latent_stats(train_latents)
    empty = eqx.filter_eval_shape(Mouth, config, jax.random.key(0), mean, scale)
    return eqx.combine(params, eqx.filter(empty, lambda x: not isinstance(x, jax.ShapeDtypeStruct)))


def train_part(params, state, data, key, first, config, steps):
    """`steps` training steps from step number `first`. Step i always uses the same random numbers.

    data: prompts [n, prompt_length], latents [n, latent_dim], answers_in [n, sentence_length - 1],
    targets [n, sentence_length - 1]. The targets of the twin and the prompt-only arm live in the same shapes.
    Returns (params, state, loss of every step).
    """
    optimizer = make_optimizer(config)

    def one(carry, i):
        params, state = carry
        batch_key, drop_key = jax.random.split(jax.random.fold_in(key, i))
        rows = jax.random.randint(batch_key, (config.batch,), 0, data["prompts"].shape[0])
        keys = jax.random.split(drop_key, config.batch) if config.dropout > 0 else None

        def loss_of(p):
            model = with_parameters(config, p)
            return loss_fn(model, data["prompts"][rows], data["latents"][rows], data["answers_in"][rows],
                           data["targets"][rows], keys)

        loss, grads = jax.value_and_grad(loss_of)(params)
        updates, state = optimizer.update(grads, state, params)
        # The projector's mean and scale are facts about the training latents, so weight decay and the
        # optimizer must not move them. Zeroing their updates is the tiny mouth's way (jepa_play/mouth.py).
        if config.soft_tokens > 0:
            updates = eqx.tree_at(lambda p: (p.projector.mean, p.projector.scale), updates, replace_fn=jnp.zeros_like)
        return (optax.apply_updates(params, updates), state), loss

    (params, state), losses = jax.lax.scan(one, (params, state), first + jnp.arange(steps))
    return params, state, losses


# --- generating ---


@eqx.filter_jit
def _answer_logits(mouth, prompts, latents, answers_in):
    """Logits [n, sentence_length - 1, vocab] for the token after every answer position. One compile per shape."""
    return logits_of(mouth, prompts, latents, answers_in)


def speak(mouth, prompts, latents, config, chunk=512, *, source='lm_mouth'):
    """Greedy sentences for a batch. Returns ids [n, sentence_length - 2] (bos left out) and their texts.

    Position i of the answer predicts token i + 1, so generation reads the logits at the newest real token -
    the padded tail of the buffer is masked and was never a training-time prediction position.
    """
    prompts, latents = np.asarray(prompts), np.asarray(latents, np.float32)
    out = np.full((len(prompts), config.sentence_length - 2), PAD, np.int32)
    for begin in range(0, len(prompts), chunk):
        n = min(chunk, len(prompts) - begin)
        part = jnp.asarray(prompts[begin : begin + chunk]), jnp.asarray(latents[begin : begin + chunk])
        answer = np.full((n, config.sentence_length - 1), PAD, np.int32)
        answer[:, 0] = BOS
        done = np.zeros(n, bool)
        for i in range(config.sentence_length - 2):
            logits = np.asarray(_answer_logits(mouth, part[0], part[1], jnp.asarray(answer)))[:, i]
            nxt = logits.argmax(-1)
            nxt[done] = PAD
            answer[:, i + 1], done = nxt, done | (nxt == EOS)
            if done.all():
                break
        out[begin : begin + chunk] = answer[:, 1:]
    states = latents if config.soft_tokens else prompts
    field = 'latent' if config.soft_tokens else 'prompt_ids'
    return out, emit_sentences(map(decode, out), states, f'{source}.{field}')


# --- the per-segment interface of the visual stream ---


@dataclass(frozen=True)
class LatentSegment:
    """One text segment's latent, with the id and order the `ExpressionStream` of jepa_play.expression takes."""

    query_id: int
    segment_index: int
    latent: np.ndarray  # float32 [latent_dim], read-only snapshot

    def __post_init__(self):
        self.latent.setflags(write=False)


def segments(latents, query_id=0):
    """One segment per latent, in the order given. Feed them to the visual stream with `send_to_stream`."""
    latents = np.asarray(latents, np.float32)
    return [LatentSegment(query_id, i, np.array(latents[i], np.float32, copy=True)) for i in range(len(latents))]


def send_to_stream(stream, latents, query_id=0):
    """Submit every segment to an ExpressionStream without waiting for the renderer. Returns the segment count."""
    count = 0
    for segment in segments(latents, query_id):
        stream.submit(segment.query_id, segment.segment_index, segment.latent)
        count += 1
    return count
