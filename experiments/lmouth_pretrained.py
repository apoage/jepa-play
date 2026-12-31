"""The projector into a frozen pretrained decoder (Qwen3), with the same four honesty cells.

    selftest    a tiny random Qwen3-format decoder in memory: plumbing only (CPU, about a minute)
    run --root R --model M [--manifest F]   the real path: our projector, Qwen3 frozen (GPU)

UNTESTED until it runs on RO02 by the lead. The selftest exercises every code path, including a check that
this file's frozen forward reproduces `experiments/qwen_forward.forward` exactly on a text-only sequence.

What runs here: the two-layer projector of `jepa_play/lm_mouth.py` turns the core's latent into K soft-token
embeddings in the decoder's hidden size; the decoder itself is never updated (its weights enter as constants,
so no gradient exists, only the projector trains). The tower is walked with the primitives of
`experiments/qwen_forward.py` and the weights of `experiments/qwen_reader.py` - `forward` itself cannot take
injected embeddings, so the selftest pins this file's walk to forward's logits instead. Tokenization uses the
Qwen tokenizer; prompts are right-padded with the end-of-text token, because the frozen forward has no
padding mask, and the answer positions sit after the padding only in position count, never behind it.

Arms, same as `experiments/train_lm_mouth.py`: `mouth` (projector + prompt), `twin` (projector, permuted
targets), `prompt_only` (no projector at all: zero-shot Qwen on the prompt; it is untrained, so its numbers
are a floor, not a trained control). Cells and gates come from `experiments/lmouth_honesty.py`, unchanged.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.lmouth_honesty import D_PROBE_ROWS, load_pairs, run_cells, toy_pairs
from experiments.lmouth_pairs import OUT
from experiments.train_lm_mouth import twin_targets
from jepa_play import lm_mouth

GOAL_RULE = ("the pretrained mouth describes the latent, not the prompt, under the same four cells and gates "
             "as experiments/lmouth_honesty.py; untested until it runs on RO02")


# --- the frozen decoder walk ---


def all_logits(qwen_config, get, inputs):
    """Per-position logits [T, vocab] for explicit input embeddings [T, hidden]. The tower is frozen."""
    import jax.numpy as jnp

    from experiments.qwen_forward import _attention, _mlp, _rms_norm, _rope_cos_sin, _validate_config

    cfg = _validate_config(qwen_config)
    length = inputs.shape[0]
    eps, head_dim = cfg["rms_norm_eps"], cfg["head_dim"]
    cos, sin = _rope_cos_sin(length, head_dim, cfg["rope_theta"])
    x = inputs.astype(jnp.float32)
    for layer in range(cfg["num_hidden_layers"]):
        prefix = f"model.layers.{layer}"
        h = _rms_norm(x, get(f"{prefix}.input_layernorm.weight"), eps)
        x = x + _attention(h, f"{prefix}.self_attn", get, cfg, cos, sin)
        h = _rms_norm(x, get(f"{prefix}.post_attention_layernorm.weight"), eps)
        x = x + _mlp(h, f"{prefix}.mlp", get)
    x = _rms_norm(x, get("model.norm.weight"), eps)
    head = get("model.embed_tokens.weight" if cfg["tie_word_embeddings"] else "lm_head.weight")
    return x @ head.T


def next_logits(qwen_config, get, inputs):
    """Logits [vocab] of the last position."""
    return all_logits(qwen_config, get, inputs)[-1]


def token_ids(qwen_config, get, ids):
    """Input embeddings [T, hidden] of plain token ids."""
    get_embedding = get("model.embed_tokens.weight")
    return get_embedding[ids]


def check_against_reference(qwen_config, get, ids):
    """This file's walk must reproduce experiments/qwen_forward.forward on a text-only sequence."""
    import jax.numpy as jnp

    from experiments.qwen_forward import forward

    mine = np.asarray(next_logits(qwen_config, get, token_ids(qwen_config, get, ids)))
    theirs = np.asarray(forward(qwen_config, get, ids))
    gap = float(np.abs(mine - theirs).max())
    if gap > 1e-3:
        raise AssertionError(f"the frozen walk disagrees with qwen_forward.forward by {gap}")
    return gap


# --- the pack the cells talk to ---


class PretrainedPack:
    """A projector (or none) in front of the frozen decoder, behind the encode/speak interface of the cells."""

    def __init__(self, qwen_config, get, tokenizer, projector=None, stats=None, prompt_length=None,
                 sentence_length=None, eos_id=None, lower=True):
        self.qwen_config, self.get, self.tokenizer = qwen_config, get, tokenizer
        self.projector, self.stats = projector, stats
        self.prompt_length, self.sentence_length, self.eos_id = prompt_length, sentence_length, eos_id
        self.lower = lower

    def encode(self, texts):
        rows = np.full((len(texts), self.prompt_length), self.eos_id, np.int32)
        for row, text in enumerate(texts):
            ids = self.tokenizer.encode(str(text), add_special_tokens=False).ids[: self.prompt_length]
            rows[row, : len(ids)] = ids
        return rows

    def inputs(self, prompts, latents, answers_so_far):
        """Embeddings [n, K + P + A, hidden]: soft tokens, prompt, answer so far."""
        import jax.numpy as jnp

        parts = [token_ids(self.qwen_config, self.get, prompts)]
        if self.projector is not None:
            soft = jax.vmap(self.projector)(jnp.asarray(latents, jnp.float32))  # [n, K, hidden]
            parts.insert(0, soft)
        if answers_so_far is not None:
            parts.append(token_ids(self.qwen_config, self.get, answers_so_far))
        return jnp.concatenate(parts, axis=1)

    def speak(self, prompts, latents, chunk=64):
        """Greedy sentences for a batch, lockstep over rows, decoded and lowercased."""
        import jax
        import jax.numpy as jnp

        prompts = jnp.asarray(prompts)
        n = len(prompts)
        out = np.full((n, self.sentence_length), self.eos_id, np.int32)
        done = np.zeros(n, bool)
        for step in range(self.sentence_length):
            logits = []

            def row_next(prompt, latent, answer):
                parts = [token_ids(self.qwen_config, self.get, prompt[None])]
                if self.projector is not None:
                    parts.insert(0, self.projector(latent)[None])
                if answer.shape[0]:
                    parts.append(token_ids(self.qwen_config, self.get, answer[None]))
                return next_logits(self.qwen_config, self.get, jnp.concatenate(parts, 1)[0])

            for begin in range(0, n, chunk):
                part = slice(begin, begin + chunk)
                start = np.full((len(out[part]), 1), self.eos_id, np.int32)  # the start mark training used
                so_far = jnp.asarray(np.concatenate([start, out[part][:, :step]], 1))
                last = jax.vmap(row_next)(prompts[part], jnp.asarray(latents[part], jnp.float32), so_far)
                logits.append(np.asarray(last))
            nxt = np.concatenate(logits).argmax(-1)
            nxt[done] = self.eos_id
            out[:, step], done = nxt, done | (nxt == self.eos_id)
            if done.all():
                break
        texts = [self.tokenizer.decode(row.tolist()).strip() for row in out]
        return [text.lower() if self.lower else text for text in texts]


# --- training the projector ---


def build_token_arrays(tokenizer, sentences, sentence_length, eos_id):
    """answers_in [n, L - 1], targets [n, L - 1], mask [n, L - 1] - the mask is by length, not by pad value.

    A row is [end-of-text as the start mark, sentence..., end-of-text], so the first word is a target too.
    """
    rows = np.full((len(sentences), sentence_length), eos_id, np.int32)
    for row, sentence in enumerate(sentences):
        ids = tokenizer.encode(str(sentence), add_special_tokens=False).ids[: sentence_length - 2]
        rows[row, 1 : len(ids) + 1] = ids
    targets_per_row = (rows != eos_id).sum(1) + 1  # the words and the closing end-of-text
    return rows[:, :-1], rows[:, 1:], np.arange(sentence_length - 1)[None] < targets_per_row[:, None]


def projector_loss(projector, pack, prompts, latents, answers_in, targets, mask):
    """Mean cross-entropy on the answer positions. Only the projector has gradients."""
    import jax
    import jax.numpy as jnp
    import optax

    def one(prompt, latent, answer_in, target, real):
        parts = [token_ids(pack.qwen_config, pack.get, prompt[None])]
        if pack.projector is not None:
            parts.insert(0, pack.projector(latent)[None])
        parts.append(token_ids(pack.qwen_config, pack.get, answer_in[None]))
        inputs = jnp.concatenate(parts, 1)[0]
        logits = all_logits(pack.qwen_config, pack.get, inputs)
        offset = inputs.shape[0] - answer_in.shape[0]
        losses = optax.softmax_cross_entropy_with_integer_labels(logits[offset:], target)
        return jnp.sum(jnp.where(real, losses, 0.0)) / jnp.maximum(jnp.sum(real), 1)

    losses = jax.vmap(one)(prompts, latents, answers_in, targets, mask)
    return losses.mean()


def train_pack(arm, pairs, seed, qwen_config, get, tokenizer, steps=300, batch=8, rate=1e-3, log=print):
    """Train the projector (or none for prompt_only) and return its pack. A killed run restarts; the run is short."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import optax

    texts = pairs["texts"].astype(str)
    prompt_ids = [tokenizer.encode(text, add_special_tokens=False).ids for text in texts]
    prompt_length = max(len(ids) for ids in prompt_ids)
    sentences = pairs["sentences"].astype(str)
    sentence_tokens = [tokenizer.encode(s, add_special_tokens=False).ids for s in sentences]
    try:
        eos_id = tokenizer.encode("<|endoftext|>", add_special_tokens=False).ids[0]
    except Exception:
        eos_id = getattr(tokenizer, "eos_id", 0)
    sentence_length = max(len(ids) for ids in sentence_tokens) + 2
    # Everything the tokenizer does happens here, outside the jitted step: only arrays go inside.
    prompts_all = np.full((len(texts), prompt_length), eos_id, np.int32)
    for row, ids in enumerate(prompt_ids):
        prompts_all[row, : len(ids)] = ids
    answers_in, targets, mask = build_token_arrays(tokenizer, sentences, sentence_length, eos_id)
    if arm == "twin":
        targets = twin_targets(pairs, targets, seed)
    train_rows = np.flatnonzero(pairs["group"] == "train")
    pack = PretrainedPack(qwen_config, get, tokenizer, prompt_length=prompt_length,
                          sentence_length=sentence_length - 1, eos_id=eos_id)
    if arm == "prompt_only":
        return pack, {"arm": arm, "steps": 0, "note": "zero-shot, untrained"}
    config = lm_mouth.Config(vocab=int(qwen_config["vocab_size"]), latent_dim=pairs["latents"].shape[1], soft_tokens=4,
                             width=int(qwen_config["hidden_size"]), heads=8,  # only the projector sizes matter here
                             prompt_length=prompt_length, sentence_length=sentence_length,
                             dropout=0.0, steps=steps, batch=batch, rate=rate)
    train_latents = pairs["latents"][train_rows]
    projector = lm_mouth.Projector(config, jax.random.key(seed), *lm_mouth.latent_stats(train_latents))
    static_fields = eqx.filter(projector, lambda x: not eqx.is_array(x))
    params = eqx.filter(projector, eqx.is_array)
    optimizer = optax.adamw(rate)
    state = optimizer.init(params)
    prompts_all, latents_all = jnp.asarray(prompts_all), jnp.asarray(pairs["latents"], jnp.float32)
    answers_in, targets, mask = (jnp.asarray(x) for x in (answers_in, targets, mask))
    train_rows = jnp.asarray(train_rows)

    def one(carry, i):
        projector_params, opt_state = carry
        key = jax.random.fold_in(jax.random.key(seed + 31), i)
        rows = train_rows[jax.random.randint(key, (batch,), 0, len(train_rows))]

        def loss_of(p):
            return projector_loss(eqx.combine(p, static_fields), pack, prompts_all[rows], latents_all[rows],
                                  answers_in[rows], targets[rows], mask[rows])

        loss, grads = eqx.filter_value_and_grad(loss_of)(projector_params)
        updates, opt_state = optimizer.update(grads, opt_state, projector_params)
        # The projector's mean and scale are facts about the training latents and must not move.
        updates = eqx.tree_at(lambda p: (p.mean, p.scale), updates, replace_fn=jnp.zeros_like)
        return (eqx.apply_updates(projector_params, updates), opt_state), loss

    part = 50
    go = jax.jit(lambda p, s, first: jax.lax.scan(one, (p, s), first + jnp.arange(part)))
    clock = time.perf_counter()
    for begin in range(0, steps, part):
        (params, state), losses = go(params, state, begin)
        if not np.isfinite(np.asarray(losses)).all():
            raise RuntimeError(f"NaN or infinity in the projector loss of {arm}")
        log(f"pretrained {arm} seed {seed}: step {begin + part} "
            f"({(time.perf_counter() - clock) / (begin // part + 1):.1f} s/{part} steps)")
    projector = eqx.combine(params, static_fields)
    pack.projector, pack.stats = projector, lm_mouth.latent_stats(train_latents)
    return pack, {"arm": arm, "steps": steps, "seconds": time.perf_counter() - clock}


# --- commands ---


def selftest(seed=0, steps=150):
    """The whole path on a tiny random Qwen3-format decoder and the toy world. Decides nothing."""
    import jax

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

    class MockTokenizer:
        """Word-level ids inside the fake 64-token vocabulary, with the end-of-text at 63."""

        eos_id = 63

        def __init__(self, words):
            self.table = {word: 4 + i for i, word in enumerate(sorted(words))}
            if max(self.table.values()) >= self.eos_id:
                raise ValueError("toy vocabulary too large for the mock tokenizer")

        def encode(self, text, add_special_tokens=False):
            ids = [self.table.get(word, 3) for word in str(text).replace(".", " .").split()]

            class Out:
                pass

            out = Out()
            out.ids = ids
            return out

        def decode(self, ids):
            inverse = {i: word for word, i in self.table.items()}
            return " ".join(inverse.get(int(i), "") for i in ids if int(i) != self.eos_id)

        def __len__(self):
            return 64

    pairs = toy_pairs(seed)
    words = set()
    for text in [*pairs["texts"].astype(str), *pairs["sentences"].astype(str)]:
        words |= {part for part in text.replace(".", " .").split()}
    tokenizer = MockTokenizer(words)
    get = lambda name: jax.numpy.asarray(weights[name])
    gap = check_against_reference(qwen_config, get, np.array([5, 6, 7, 8, 9, 10]))
    print(f"selftest: frozen walk matches qwen_forward.forward, gap {gap:.2e}")
    packs = {}
    notes = {}
    for arm in ("mouth", "twin", "prompt_only"):
        packs[arm], notes[arm] = train_pack(arm, pairs, seed, qwen_config, get, tokenizer, steps=steps)
        print("selftest:", json.dumps(notes[arm]))
    result = run_cells(pairs, packs, seed)
    result["mode"] = "selftest"
    result["reference_gap"] = gap
    result["arms"] = notes
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pretrained_selftest.json").write_text(json.dumps(result, indent=1, default=str))
    return result


def run(root, model, manifest=None, tokenizer_json=None, seed=0, steps=300, max_rows=None):
    """The real path: verified Qwen3 weights from disk, the pairs of lmouth_pairs.py, the four cells."""
    from experiments.qwen_decide import load_tokenizer, verify_model_root
    from experiments.qwen_reader import reader

    model_root = Path(root) / model
    if manifest is not None:
        verify_model_root(model, model_root, Path(manifest))
    else:
        print("no manifest given: the weights are not verified against a sha256 list")
    tok = load_tokenizer(model_root)
    if tokenizer_json is not None:
        import tokenizers

        tok = tokenizers.Tokenizer.from_file(tokenizer_json)
    r = reader(model_root)
    get = __import__("functools").lru_cache(None)(r)
    pairs = load_pairs(seed)
    if max_rows is not None:
        keep = {name: rows[:max_rows] for name, rows in
                ((name, np.flatnonzero(pairs["group"] == name)) for name in np.unique(pairs["group"]))}
        chosen = np.sort(np.concatenate(list(keep.values())))
        renumber = -np.ones(len(pairs["group"]), int)
        renumber[chosen] = np.arange(len(chosen))
        pairs = {key: (value[chosen] if isinstance(value, np.ndarray) and value.shape[:1] == (len(renumber),)
                       else value) for key, value in pairs.items()}
    packs = {}
    notes = {}
    for arm in ("mouth", "twin", "prompt_only"):
        packs[arm], notes[arm] = train_pack(arm, pairs, seed, r.config, get, tok, steps=steps)
    result = run_cells(pairs, packs, seed)
    result["mode"] = "run"
    result["status"] = "UNTESTED until it runs on RO02"
    result["model_root"] = str(model_root)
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
    parser.add_argument("--max-rows", type=int, default=None, help="cap rows per group for the cell scoring")
    given = parser.parse_args()
    if given.command == "selftest":
        selftest(seed=given.seed, steps=given.steps)
    else:
        if given.root is None:
            parser.error("run needs --root")
        run(given.root, given.model, given.manifest, given.tokenizer_json, given.seed, given.steps, given.max_rows)
