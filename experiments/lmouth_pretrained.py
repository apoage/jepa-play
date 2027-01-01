"""The projector into a frozen pretrained decoder (Qwen3), with the same four honesty cells.

    selftest [--out DIR]    a tiny random Qwen3-format decoder in memory: plumbing only (CPU, about a minute)
    run --root R --model M [--manifest F]   the real path: our projector, Qwen3 frozen (GPU)
    run ... --memcheck      one training step and one scoring batch, then the peak device memory, and stop

UNTESTED on real weights until the lead runs it on RO02. The selftest exercises the code paths, including a check
that this file's frozen forward reproduces `experiments/qwen_forward.forward` on text-only sequences; `run` makes
the same check on the real weights, on several texts, before anything is trained.

What runs here: the two-layer projector of `jepa_play/lm_mouth.py` turns the core's latent into K soft-token
embeddings in the decoder's hidden size; the decoder itself is never updated (only the projector has gradients).
The tower is walked with the primitives of `experiments/qwen_forward.py` and the weights of
`experiments/qwen_reader.py`, held on the device in BF16 and passed to the jitted steps as arguments - `forward`
itself cannot take injected embeddings. A row is [soft tokens, prompt, sentence, end-of-text, padding]: the sentence
follows the prompt directly, padding only ever comes behind it (attention is causal, so no mask is needed), and there
is no start mark: the first word is read at the prompt's last token. Sentences are tokenized with a leading space.

Arms and prompts as in experiments/lmouth_pairs.py, protocol 2: `mouth` (projector + fixed prompt), `twin`
(projector, whole training sentences permuted), `prompt_only` (no projector at all: zero-shot Qwen on the full scene
and question; it is untrained, so its numbers are a floor, not a trained control). Cells and gates come from
`experiments/lmouth_honesty.py`. `--max-rows` samples the scoring rows at random (seeded); training rows are never
capped.

A worktree has no checkpoints: the pairs file is built where JEPA_PLAY_MAIN names the checkout that has them.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jepa_play.response import emit_sentences
from experiments.lmouth_honesty import D_PROBE_ROWS, load_pairs, run_cells, toy_pairs
from experiments.lmouth_pairs import OUT
from experiments.train_lm_mouth import arm_texts, twin_source
from jepa_play import lm_mouth
from jepa_play.core import split_words

GOAL_RULE = ("the pretrained mouth describes the latent, not the prompt, under the same four cells and gates "
             "as experiments/lmouth_honesty.py; untested until it runs on RO02")


# --- the frozen decoder walk ---


def walk(qwen_config, get, inputs):
    """The tower on explicit input embeddings [T, hidden] -> normed hidden states [T, hidden]. Frozen.

    Each layer is checkpointed: the backward pass recomputes it instead of keeping an FP32 copy of every weight.
    """
    import jax
    import jax.numpy as jnp

    from experiments.qwen_forward import _attention, _mlp, _rms_norm, _rope_cos_sin, _validate_config

    cfg = _validate_config(qwen_config)
    eps = cfg["rms_norm_eps"]
    cos, sin = _rope_cos_sin(inputs.shape[0], cfg["head_dim"], cfg["rope_theta"])

    def layer(x, prefix):
        h = _rms_norm(x, get(f"{prefix}.input_layernorm.weight"), eps)
        x = x + _attention(h, f"{prefix}.self_attn", get, cfg, cos, sin)
        h = _rms_norm(x, get(f"{prefix}.post_attention_layernorm.weight"), eps)
        return x + _mlp(h, f"{prefix}.mlp", get)

    x = inputs.astype(jnp.float32)
    for number in range(cfg["num_hidden_layers"]):
        x = jax.checkpoint(lambda x, prefix=f"model.layers.{number}": layer(x, prefix))(x)
    return _rms_norm(x, get("model.norm.weight"), eps)


def head_logits(qwen_config, get, hidden):
    """Logits of the given positions only: [..., hidden] -> [..., vocab]."""
    import jax.numpy as jnp

    from experiments.qwen_forward import _linear, _validate_config

    tied = _validate_config(qwen_config)["tie_word_embeddings"]
    head = get("model.embed_tokens.weight" if tied else "lm_head.weight")
    return _linear(hidden, jnp.asarray(head, jnp.float32))


def token_ids(qwen_config, get, ids):
    """Input embeddings [T, hidden] of plain token ids."""
    import jax.numpy as jnp

    return jnp.asarray(get("model.embed_tokens.weight")[ids], jnp.float32)


def next_logits(qwen_config, get, inputs):
    """Logits [vocab] of the last position."""
    return head_logits(qwen_config, get, walk(qwen_config, get, inputs)[-1])


def load_weights(read, names, dtype):
    """{name: array on the device} in `dtype`. BF16 for BF16-origin weights loses nothing against the reader's FP32."""
    import jax.numpy as jnp

    return {name: jnp.asarray(read(name), dtype) for name in names}


def check_against_reference(qwen_config, weights, texts_ids, reference_get=None):
    """The jitted walk must reproduce experiments/qwen_forward.forward on text-only sequences. Returns the worst gap."""
    import jax
    import jax.numpy as jnp

    from experiments.qwen_forward import forward

    reference_get = reference_get or weights.__getitem__

    @jax.jit
    def mine(weights, ids):
        get = weights.__getitem__
        return next_logits(qwen_config, get, token_ids(qwen_config, get, ids))

    worst = 0.0
    for ids in texts_ids:
        ids = jnp.asarray(ids, jnp.int32)
        theirs = np.asarray(forward(qwen_config, reference_get, ids))
        worst = max(worst, float(np.abs(np.asarray(mine(weights, ids)) - theirs).max()))
    if not worst <= 1e-3:
        raise AssertionError(f"the frozen walk disagrees with qwen_forward.forward by {worst}")
    return worst


# --- rows of tokens ---


def end_of_text_id(tokenizer):
    """The one id of <|endoftext|>, used to pad and to end a sentence. No fallback."""
    ids = tokenizer.encode("<|endoftext|>", add_special_tokens=False).ids
    if len(ids) != 1:
        raise ValueError(f"<|endoftext|> must be exactly one token, got {ids}")
    return ids[0]


def row_inputs(qwen_config, get, projector, prompt, latent, answer, eos_id):
    """(embeddings [K + P + A, hidden], place of the prompt's last token) of one row.

    The answer follows the prompt's last real token; the padding comes behind the answer. `prompt` is right-padded
    with end-of-text, `answer` is the sentence so far (or the whole sentence in training), padded the same way.
    """
    import jax.numpy as jnp

    length, room = prompt.shape[0], answer.shape[0]
    real = jnp.sum(prompt != eos_id)
    place = jnp.arange(length + room)
    ids = jnp.where(place < real, prompt[jnp.minimum(place, length - 1)], answer[jnp.clip(place - real, 0, room - 1)])
    inputs = token_ids(qwen_config, get, ids)
    soft = 0
    if projector is not None:
        tokens = projector(latent)
        soft = tokens.shape[0]
        inputs = jnp.concatenate([tokens, inputs])
    return inputs, soft + real - 1


def build_token_arrays(tokenizer, sentences, sentence_length, eos_id):
    """rows [n, L] = [sentence..., end-of-text...], mask [n, L] (the words and the closing end-of-text).

    The row is both the decoder's input after the prompt and the target: position i of the answer is read one token
    before it stands there.
    """
    rows = np.full((len(sentences), sentence_length), eos_id, np.int32)
    mask = np.zeros((len(sentences), sentence_length), bool)
    for row, sentence in enumerate(sentences):
        ids = tokenizer.encode(" " + str(sentence), add_special_tokens=False).ids
        if len(ids) >= sentence_length or eos_id in ids:
            raise ValueError(f"sentence does not fit in {sentence_length - 1} tokens: {sentence!r}")
        rows[row, : len(ids)] = ids
        mask[row, : len(ids) + 1] = True
    return rows, mask


# --- the pack the cells talk to ---


class PretrainedPack:
    """A projector (or none) in front of the frozen decoder, behind the encode/speak interface of the cells."""

    def __init__(self, qwen_config, weights, tokenizer, projector=None, stats=None, prompt_length=None,
                 sentence_length=None, eos_id=None, lower=True, source='pretrained'):
        self.source = source
        self.qwen_config, self.weights, self.tokenizer = qwen_config, weights, tokenizer
        self.projector, self.stats = projector, stats
        self.prompt_length, self.sentence_length, self.eos_id = prompt_length, sentence_length, eos_id
        self.lower = lower

    def encode(self, texts):
        rows = np.full((len(texts), self.prompt_length), self.eos_id, np.int32)
        for row, text in enumerate(texts):
            ids = self.tokenizer.encode(str(text), add_special_tokens=False).ids
            if not 0 < len(ids) <= self.prompt_length or self.eos_id in ids:
                raise ValueError(f"prompt does not fit in {self.prompt_length} tokens: {text!r}")
            rows[row, : len(ids)] = ids
        return rows

    def speak(self, prompts, latents, chunk=64):
        """Greedy sentences for a batch, lockstep over rows, decoded and lowercased. Only one position is read."""
        import equinox as eqx
        import jax
        import jax.numpy as jnp

        qwen_config, eos_id = self.qwen_config, self.eos_id

        @eqx.filter_jit
        def next_tokens(weights, projector, prompts, latents, answers, step):
            get = weights.__getitem__

            def one(prompt, latent, answer):
                inputs, last = row_inputs(qwen_config, get, projector, prompt, latent, answer, eos_id)
                return head_logits(qwen_config, get, walk(qwen_config, get, inputs)[last + step]).argmax(-1)

            return jax.vmap(one)(prompts, latents, answers)

        n = len(prompts)
        out = np.full((n, self.sentence_length), self.eos_id, np.int32)
        for begin in range(0, n, chunk):
            real = min(chunk, n - begin)
            take = np.minimum(np.arange(begin, begin + chunk), n - 1)  # a full chunk: one compiled shape
            prompt, latent = jnp.asarray(prompts)[take], jnp.asarray(latents, jnp.float32)[take]
            answer = np.full((chunk, self.sentence_length), self.eos_id, np.int32)
            done = np.zeros(chunk, bool)
            for step in range(self.sentence_length):
                nxt = np.array(next_tokens(self.weights, self.projector, prompt, latent, jnp.asarray(answer), step))
                nxt[done] = self.eos_id
                answer[:, step], done = nxt, done | (nxt == self.eos_id)
                if done.all():
                    break
            out[begin : begin + real] = answer[:real]
        texts = [self.tokenizer.decode([int(i) for i in row if i != self.eos_id]).strip() for row in out]
        states = latents if self.projector is not None else prompts
        field = 'latent' if self.projector is not None else 'prompt_ids'
        return emit_sentences((text.lower() if self.lower else text for text in texts), states, f'{self.source}.{field}')


# --- training the projector ---


def projector_loss(projector, qwen_config, get, prompts, latents, sentences, mask, eos_id):
    """Mean cross-entropy on the sentence tokens and the closing end-of-text. Only the projector has gradients."""
    import jax
    import jax.numpy as jnp
    import optax

    def one(prompt, latent, sentence, real):
        inputs, last = row_inputs(qwen_config, get, projector, prompt, latent, sentence, eos_id)
        hidden = walk(qwen_config, get, inputs)[last + jnp.arange(sentence.shape[0])]
        losses = optax.softmax_cross_entropy_with_integer_labels(head_logits(qwen_config, get, hidden), sentence)
        return jnp.sum(jnp.where(real, losses, 0.0)) / jnp.maximum(jnp.sum(real), 1)

    return jax.vmap(one)(prompts, latents, sentences, mask).mean()


def train_pack(arm, pairs, seed, qwen_config, weights, tokenizer, steps=300, batch=8, rate=1e-3, log=print):
    """Train the projector (or none for prompt_only) and return its pack. A killed run restarts; the run is short."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import optax

    eos_id = end_of_text_id(tokenizer)
    texts = arm_texts(pairs, arm)
    prompt_length = max(len(tokenizer.encode(text, add_special_tokens=False).ids) for text in set(texts))
    sentences = pairs["sentences"].astype(str)
    sentence_length = max(len(tokenizer.encode(" " + s, add_special_tokens=False).ids) for s in set(sentences)) + 1
    pack = PretrainedPack(qwen_config, weights, tokenizer, prompt_length=prompt_length,
                          sentence_length=sentence_length, eos_id=eos_id, source=f'pretrained.{arm}.seed{seed}')
    if arm == "prompt_only":
        return pack, {"arm": arm, "steps": 0, "note": "zero-shot, untrained"}
    # Everything the tokenizer does happens here, outside the jitted step: only arrays go inside.
    prompts_all = pack.encode(texts)
    rows_all, mask_all = build_token_arrays(tokenizer, sentences, sentence_length, eos_id)
    if arm == "twin":
        source = twin_source(pairs, seed)  # the whole row moves: sentence and mask together
        rows_all, mask_all = rows_all[source], mask_all[source]
    config = lm_mouth.Config(vocab=int(qwen_config["vocab_size"]), latent_dim=pairs["latents"].shape[1], soft_tokens=4,
                             width=int(qwen_config["hidden_size"]), heads=8,  # only the projector sizes matter here
                             prompt_length=prompt_length, sentence_length=sentence_length,
                             dropout=0.0, steps=steps, batch=batch, rate=rate)
    train_rows = np.flatnonzero(pairs["group"] == "train")
    train_latents = pairs["latents"][train_rows]
    projector = lm_mouth.Projector(config, jax.random.key(seed), *lm_mouth.latent_stats(train_latents))
    params, static_fields = eqx.partition(projector, eqx.is_array)
    optimizer = optax.adamw(rate)
    state = optimizer.init(params)
    data = tuple(jnp.asarray(x) for x in (prompts_all, np.asarray(pairs["latents"], np.float32), rows_all, mask_all))
    train_rows = jnp.asarray(train_rows)

    @jax.jit
    def step(weights, params, state, data, train_rows, i):
        prompts, latents, rows, mask = data
        key = jax.random.fold_in(jax.random.key(seed + 31), i)
        chosen = train_rows[jax.random.randint(key, (batch,), 0, len(train_rows))]

        def loss_of(p):
            return projector_loss(eqx.combine(p, static_fields), qwen_config, weights.__getitem__, prompts[chosen],
                                  latents[chosen], rows[chosen], mask[chosen], eos_id)

        loss, grads = jax.value_and_grad(loss_of)(params)
        updates, state = optimizer.update(grads, state, params)
        # The projector's mean and scale are facts about the training latents and must not move.
        updates = eqx.tree_at(lambda p: (p.mean, p.scale), updates, replace_fn=jnp.zeros_like)
        return eqx.apply_updates(params, updates), state, loss

    clock = time.perf_counter()
    for i in range(steps):
        params, state, loss = step(weights, params, state, data, train_rows, i)
        if (i + 1) % 50 == 0 or i + 1 == steps:
            if not np.isfinite(float(loss)):
                raise RuntimeError(f"NaN or infinity in the projector loss of {arm}")
            log(f"pretrained {arm} seed {seed}: step {i + 1} loss {float(loss):.4f} "
                f"({(time.perf_counter() - clock) / (i + 1):.2f} s/step)")
    pack.projector, pack.stats = eqx.combine(params, static_fields), lm_mouth.latent_stats(train_latents)
    return pack, {"arm": arm, "steps": steps, "seconds": time.perf_counter() - clock}


# --- commands ---


def toy_decoder(seed=0):
    """(config, weights) of a tiny random Qwen3-format decoder."""
    rng = np.random.default_rng(seed)
    qwen_config = {"model_type": "qwen3", "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                   "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "vocab_size": 64,
                   "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": True}
    weights = {"model.embed_tokens.weight": rng.normal(size=(64, 32)) * 0.05,
               "model.norm.weight": np.ones(32)}
    for layer in range(2):
        prefix = f"model.layers.{layer}"
        sizes = {"input_layernorm.weight": (32,), "post_attention_layernorm.weight": (32,),
                 "self_attn.q_proj.weight": (32, 32), "self_attn.k_proj.weight": (16, 32),
                 "self_attn.v_proj.weight": (16, 32), "self_attn.o_proj.weight": (32, 32),
                 "self_attn.q_norm.weight": (8,), "self_attn.k_norm.weight": (8,),
                 "mlp.gate_proj.weight": (64, 32), "mlp.up_proj.weight": (64, 32), "mlp.down_proj.weight": (32, 64)}
        weights.update({f"{prefix}.{name}": rng.normal(size=shape) * 0.05 for name, shape in sizes.items()})
    return qwen_config, weights


class MockTokenizer:
    """Word-level ids inside the fake 64-token vocabulary, with the end-of-text at 63."""

    eos_id = 63

    def __init__(self, pairs):
        words = {w for key in ("texts", "prompts", "sentences") for text in pairs[key].astype(str) for w in split_words(text)}
        self.table = {word: 4 + i for i, word in enumerate(sorted(words))}
        if max(self.table.values()) >= self.eos_id:
            raise ValueError("toy vocabulary too large for the mock tokenizer")

    def encode(self, text, add_special_tokens=False):
        if text == "<|endoftext|>":
            ids = [self.eos_id]
        else:
            ids = [self.table.get(word, 3) for word in split_words(str(text))]

        class Out:
            pass

        out = Out()
        out.ids = ids
        return out

    def decode(self, ids):
        inverse = {i: word for word, i in self.table.items()}
        return " ".join(inverse.get(int(i), "") for i in ids if int(i) != self.eos_id)


def selftest(seed=0, steps=150, out=None):
    """The whole path on a tiny random Qwen3-format decoder and the toy world. Decides nothing."""
    import jax

    qwen_config, weights = toy_decoder(seed)
    pairs = toy_pairs(seed)
    tokenizer = MockTokenizer(pairs)
    weights = load_weights(weights.__getitem__, weights, jax.numpy.float32)
    gap = check_against_reference(qwen_config, weights, [[5, 6, 7, 8, 9, 10], [11, 12, 4], [13]])
    print(f"selftest: frozen walk matches qwen_forward.forward, gap {gap:.2e}")
    packs = {}
    notes = {}
    for arm in ("mouth", "twin", "prompt_only"):
        packs[arm], notes[arm] = train_pack(arm, pairs, seed, qwen_config, weights, tokenizer, steps=steps)
        print("selftest:", json.dumps(notes[arm]))
    result = run_cells(pairs, packs, seed)
    result["mode"] = "selftest"
    result["reference_gap"] = gap
    result["arms"] = notes
    out = Path(out or tempfile.mkdtemp(prefix="lmouth_selftest_"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "pretrained_selftest.json").write_text(json.dumps(result, indent=1, default=str))
    print(f"selftest result: {out / 'pretrained_selftest.json'}")
    return result


def cap_eval_rows(pairs, max_rows, seed):
    """At most `max_rows` rows of every scoring group, sampled at random with the seed. Training rows are all kept."""
    group = pairs["group"]
    rng = np.random.default_rng([seed, 11_000])
    keep = []
    for name in np.unique(group):
        rows = np.flatnonzero(group == name)
        if name != "train" and len(rows) > max_rows:
            rows = rng.choice(rows, max_rows, replace=False)
        keep.append(rows)
    chosen = np.sort(np.concatenate(keep))
    per_row = lambda key, value: key not in ("objects", "sides", "protocol") and value.shape[:1] == (len(group),)
    return {key: value[chosen] if per_row(key, value) else value for key, value in pairs.items()}


def run(root, model, manifest=None, tokenizer_json=None, seed=0, steps=300, max_rows=None, memcheck=False):
    """The real path: verified Qwen3 weights from disk, the pairs of lmouth_pairs.py, the four cells."""
    import jax
    import jax.numpy as jnp

    from experiments.qwen_decide import load_tokenizer, verify_model_root
    from experiments.qwen_reader import reader

    model_root = Path(root) / model
    if manifest is not None:
        verify_model_root(model, model_root, Path(manifest))
    else:
        print("no manifest given: the weights are not verified against a sha256 list")
    if tokenizer_json is not None:
        import tokenizers

        tok = tokenizers.Tokenizer.from_file(str(tokenizer_json))
    else:
        tok = load_tokenizer(model_root)
    pairs = load_pairs(seed)
    read = reader(model_root)
    weights = load_weights(read, read.keys(), jnp.bfloat16)
    eos_id = end_of_text_id(tok)
    print(f"end-of-text id {eos_id}")
    texts = [str(pairs["texts"][0]), str(pairs["prompts"][0]), str(pairs["sentences"][0])]
    gap = check_against_reference(read.config, weights, [tok.encode(t, add_special_tokens=False).ids for t in texts], read)
    print(f"frozen walk matches qwen_forward.forward on {len(texts)} texts, worst gap {gap:.2e}")
    for key in ("prompts", "sentences"):
        ids = tok.encode((" " if key == "sentences" else "") + str(pairs[key][0]), add_special_tokens=False).ids
        print(f"one row of {key}: {pairs[key][0]!r} -> ids {ids} -> {tok.decode(ids)!r}")
    if memcheck:
        # One training step and one scoring batch of the mouth, and the longest prompts (prompt_only) once.
        for arm in ("mouth", "prompt_only"):
            pack = train_pack(arm, pairs, seed, read.config, weights, tok, steps=1)[0]
            print(f"{arm} says:", pack.speak(pack.encode(arm_texts(pairs, arm)[:64]), pairs["latents"][:64])[:3])
        stats = jax.devices()[0].memory_stats() or {}
        print(f"PEAK device memory: {stats.get('peak_bytes_in_use', 0) / 1e9:.2f} GB "
              f"of limit {stats.get('bytes_limit', 0) / 1e9:.2f} GB")
        return None
    if max_rows is not None:
        pairs = cap_eval_rows(pairs, max_rows, seed)
    packs = {}
    notes = {}
    for arm in ("mouth", "twin", "prompt_only"):
        packs[arm], notes[arm] = train_pack(arm, pairs, seed, read.config, weights, tok, steps=steps)
        rows = np.flatnonzero(pairs["group"] == "new_combination")[:3]
        said = packs[arm].speak(packs[arm].encode(arm_texts(pairs, arm)[rows]), pairs["latents"][rows])
        print(f"{arm}, decoded outputs:", list(zip(pairs["sentences"][rows].tolist(), said)))
    result = run_cells(pairs, packs, seed)
    result["mode"] = "run"
    result["status"] = "UNTESTED until it runs on RO02"
    result["model"] = model
    result["reference_gap"] = gap
    result["max_eval_rows"] = max_rows
    result["arms"] = notes
    result["goal_rule"] = GOAL_RULE
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pretrained_honesty.json").write_text(json.dumps(result, indent=1, default=str))
    out = Path("out")  # the RO02 wrapper returns only ./out/, so the lead's copy comes back from here
    out.mkdir(parents=True, exist_ok=True)
    (out / "pretrained_honesty.json").write_text(json.dumps(result, indent=1, default=str))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["selftest", "run"])
    parser.add_argument("--root", type=Path, help="parent directory containing the model directory")
    parser.add_argument("--model", default="Qwen3-4B-Instruct-2507")
    parser.add_argument("--manifest", type=Path, help="<model>.sha256 manifest; without it the weights are unverified")
    parser.add_argument("--tokenizer-json", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--max-rows", type=int, default=None, help="sample at most this many rows of each scoring group; train is never capped")
    parser.add_argument("--memcheck", action="store_true", help="one step and one scoring batch, print the peak memory")
    parser.add_argument("--out", type=Path, help="selftest only: where its json goes")
    given = parser.parse_args()
    if given.command == "selftest":
        selftest(seed=given.seed, steps=given.steps, out=given.out)
    else:
        if given.root is None:
            parser.error("run needs --root")
        run(given.root, given.model, given.manifest, given.tokenizer_json, given.seed, given.steps, given.max_rows,
            given.memcheck)
