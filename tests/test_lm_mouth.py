"""The language-model mouth: shapes, the gradient barrier, segments, a short train, the toy honesty cells."""
import json
import sys
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jepa_play import lm_mouth

TOY = dict(vocab=20, latent_dim=8, width=32, layers=2, heads=4, soft_tokens=2, prompt_length=8,
           sentence_length=8, dropout=0.0, steps=20, batch=8)


def toy_data(n=32, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "prompts": jnp.asarray(rng.integers(4, 20, (n, TOY["prompt_length"]))),
        "latents": jnp.asarray(rng.normal(size=(n, TOY["latent_dim"])).astype(np.float32)),
        "answers_in": jnp.asarray(rng.integers(0, 20, (n, TOY["sentence_length"] - 1))),
        "targets": jnp.asarray(rng.integers(1, 20, (n, TOY["sentence_length"] - 1))),
    }


def test_shapes_and_gradient_barrier():
    config = lm_mouth.Config(**TOY)
    data = toy_data()
    model = lm_mouth.with_parameters(config, lm_mouth.start(config, jax.random.key(0), data["latents"])[0],
                                     data["latents"])
    logits = lm_mouth.logits_of(model, data["prompts"][:4], data["latents"][:4], data["answers_in"][:4])
    assert logits.shape == (4, TOY["sentence_length"] - 1, TOY["vocab"])

    # No gradient reaches the core: the latent is a constant at the mouth's input, whatever produced it.
    grad = jax.grad(lambda z: lm_mouth.loss_fn(model, data["prompts"][:2], z, data["answers_in"][:2],
                                               data["targets"][:2]))(data["latents"][:2])
    assert float(jnp.abs(grad).max()) == 0.0

    # ... while the mouth's own weights do train.
    params, state = lm_mouth.start(config, jax.random.key(1), data["latents"])
    _, _, losses = lm_mouth.train_part(params, state, data, jax.random.key(2), 0, config, TOY["steps"])
    assert np.isfinite(np.asarray(losses)).all()
    assert float(losses[-1]) < float(losses[0])

    # The prompt-only arm has no projector and must not touch the latent.
    config0 = lm_mouth.Config(**{**TOY, "soft_tokens": 0})
    model0 = lm_mouth.with_parameters(config0, lm_mouth.start(config0, jax.random.key(0))[0])
    logits0 = lm_mouth.logits_of(model0, data["prompts"][:2], data["latents"][:2], data["answers_in"][:2])
    assert logits0.shape == (2, TOY["sentence_length"] - 1, TOY["vocab"])


def test_presets_land_in_the_band():
    """The brief asks for 5M to 64M parameters over the corpus vocabulary."""
    small = lm_mouth.param_count(lm_mouth.config_of("s5m", vocab=200, latent_dim=256))
    big = lm_mouth.param_count(lm_mouth.config_of("s64m", vocab=200, latent_dim=256))
    assert 5e6 <= small <= 8e6, small
    assert 55e6 <= big <= 64e6, big


def test_segments_keep_order_and_ids():
    latents = np.arange(12, dtype=np.float32).reshape(3, 4)
    segments = lm_mouth.segments(latents, query_id=17)
    assert [s.query_id for s in segments] == [17, 17, 17]
    assert [s.segment_index for s in segments] == [0, 1, 2]
    assert not segments[2].latent.flags.writeable  # an immutable snapshot goes to the renderer thread
    from jepa_play.expression import ExpressionStream, LatentVisualRenderer

    stream = ExpressionStream(LatentVisualRenderer(4).render)
    assert lm_mouth.send_to_stream(stream, latents, query_id=17) == 3
    tiles = stream.close()
    assert [(t.query_id, t.segment_index) for t in tiles] == [(17, 0), (17, 1), (17, 2)]


def test_short_train_and_checkpoint_resume(tmp_path):
    """Two 10-step parts with a checkpoint in between must equal 20 straight steps."""
    import json

    config = lm_mouth.Config(**TOY)
    data = toy_data()
    key = jax.random.key(3)
    latents = np.asarray(data["latents"])
    params, state = lm_mouth.start(config, key, latents)
    straight, _, losses = lm_mouth.train_part(params, state, data, key, 0, config, TOY["steps"])

    params, state = lm_mouth.start(config, key, latents)
    first, state, _ = lm_mouth.train_part(params, state, data, key, 0, config, TOY["steps"] // 2)
    eqx.tree_serialise_leaves(tmp_path / "ckpt.eqx", {"params": first, "state": state})
    loaded = eqx.tree_deserialise_leaves(tmp_path / "ckpt.eqx", {"params": first, "state": state})
    resumed, _, resumed_losses = lm_mouth.train_part(loaded["params"], loaded["state"], data, key,
                                                     TOY["steps"] // 2, config, TOY["steps"] // 2)
    gap = max(float(jnp.abs(a - b).max()) for a, b in
              zip(jax.tree.leaves(straight), jax.tree.leaves(resumed)))
    assert gap == 0.0, gap  # step i always uses the same random numbers, so the cut changes nothing
    assert float(losses[-1]) == float(resumed_losses[-1])


def test_speak_produces_sentences(tmp_path):
    """Greedy decoding gives ids and readable texts for the toy vocabulary."""
    config = lm_mouth.Config(**TOY)
    data = toy_data(n=8)
    vocabulary = lm_mouth.make_vocabulary(["a star on the left.", "the ball is on the right of the ring."])
    config = lm_mouth.Config(**{**TOY, "vocab": len(vocabulary) + 4})
    model = lm_mouth.with_parameters(config, lm_mouth.start(config, jax.random.key(0), data["latents"])[0],
                                     data["latents"])
    lm_mouth.with_vocabulary(vocabulary)
    ids, texts = lm_mouth.speak(model, data["prompts"], data["latents"], config)
    assert ids.shape == (8, config.sentence_length - 2)
    assert len(texts) == 8 and all(isinstance(text, str) for text in texts)


def test_honesty_script_end_to_end_on_toy_vocabulary(capsys, tmp_path):
    """The four cells run and print on the toy world; nothing is written under .data/."""
    from experiments import lmouth_honesty

    real = lmouth_honesty.OUT / "toy_honesty.json"
    before = real.stat().st_mtime_ns if real.exists() else None
    result = lmouth_honesty.toy(seed=0, out=tmp_path)
    assert (tmp_path / "toy_honesty.json").exists()
    saved = json.loads((tmp_path / "toy_honesty.json").read_text())["stream"]
    assert len((tmp_path / saved["index"]).read_text().splitlines()) == len(saved["blocks"]) > 0
    assert (real.stat().st_mtime_ns if real.exists() else None) == before
    shown = capsys.readouterr().out
    assert "GATE swap cell" in shown and "cell (d) zero" in shown
    # The toy world only holds train and new_combination rows; the smoke world holds all four cells.
    assert "new_combination" in result["cells"]
    assert "left out" in shown  # the empty cells are named, not silently dropped
    for arm in ("mouth", "twin", "prompt_only"):
        assert arm in result["cells"]["new_combination"]
        assert f"swap_{arm}" in result["cells"]["new_combination"]
    assert isinstance(result["gates"]["swap_cell_passed"], bool)
    probes = result["empty_and_noisy_latents"]
    assert set(probes) == {"zero", "train_mean", "noise_half", "noise_full"}
    for probe in probes.values():  # N2: hit rate on the row's truth, and the latent-free commonest output
        assert 0 <= probe["names_the_row_truth"] <= 1 and 0 <= probe["equals_latent_free_output"] <= 1
        assert probe["latent_free_output"] == probes["zero"]["latent_free_output"]


# --- the rework after review M2R ---

def j08_checkpoint():
    from experiments import lmouth_pairs

    path = lmouth_pairs.core_checkpoint(0, "infonce")
    if path is None:
        pytest.skip("no J08 checkpoint: set JEPA_PLAY_MAIN")
    return path


def test_core_is_read_with_j08s_word_table():
    """B1: J08 set the last level-1 training wordings aside, so they are not in its word table."""
    from experiments import lmouth_pairs
    from jepa_play import core

    vocabulary = lmouth_pairs.core_vocabulary(0)
    every_train_row = core.make_vocabulary([r["text"] for r in lmouth_pairs.build_rows(0) if r["split"] == "train"])
    assert len(vocabulary) == 135 and len(every_train_row) == 143


def test_build_fails_unless_the_core_reproduces_j08(monkeypatch):
    """B1: a core read with the wrong word table is caught before any latent is written."""
    from experiments import lmouth_pairs
    from jepa_play import core

    lmouth_pairs.require_reproduced(np.array([True, False]), np.array([True, True]))
    with pytest.raises(ValueError, match="does not reproduce"):
        lmouth_pairs.require_reproduced(np.array([True, True]), np.array([True, False]))
    checkpoint = j08_checkpoint()
    wrong = core.make_vocabulary([r["text"] for r in lmouth_pairs.build_rows(0) if r["split"] == "train"])
    monkeypatch.setattr(lmouth_pairs, "core_vocabulary", lambda seed: wrong)
    with pytest.raises(ValueError, match="does not reproduce"):
        lmouth_pairs.core_latents(0, checkpoint, 0, ["what is there?"])


def toy_world():
    from experiments import lmouth_honesty

    return lmouth_honesty.toy_pairs(0)


def toy_encoded(pairs, arm):
    from experiments import train_lm_mouth as trainer

    vocabulary = trainer.vocabulary_of(pairs)
    config = lm_mouth.Config(**{**TOY, "vocab": len(vocabulary) + 4, "latent_dim": 16, "prompt_length": 24,
                                "sentence_length": 10})
    return trainer.encode_all(pairs, config, vocabulary, arm, 0)["train"]


def test_mouth_prompt_holds_no_scene(tmp_path):
    """B2: mouth and twin see one fixed prompt; prompt_only keeps scene and question; old pairs files are refused."""
    from experiments import lmouth_pairs

    pairs = toy_world()
    mouth, twin, alone = (toy_encoded(pairs, arm) for arm in ("mouth", "twin", "prompt_only"))
    assert len(np.unique(mouth["prompts"], axis=0)) == 1 and np.array_equal(mouth["prompts"], twin["prompts"])
    assert len(np.unique(alone["prompts"], axis=0)) > 1
    assert lmouth_pairs.MOUTH_PROMPT == "what is there?"
    np.savez(tmp_path / "old.npz", texts=pairs["texts"], latents=pairs["latents"])
    with pytest.raises(ValueError, match="protocol"):
        lmouth_pairs.read_pairs(tmp_path / "old.npz")


def test_twin_moves_whole_rows():
    """B3: the twin's input sentence and targets belong to the same (other) row."""
    pairs = toy_world()
    mouth, twin = toy_encoded(pairs, "mouth"), toy_encoded(pairs, "twin")
    assert np.array_equal(twin["answers_in"][:, 1:], twin["targets"][:, :-1])
    train = pairs["group"] == "train"
    assert (twin["targets"][train] != mouth["targets"][train]).any()
    assert sorted(map(tuple, twin["targets"][train])) == sorted(map(tuple, mouth["targets"][train]))
    assert np.array_equal(twin["targets"][~train], mouth["targets"][~train])


@pytest.fixture
def toy_run_dir(tmp_path, monkeypatch):
    """A toy pairs file and a tiny preset, so that train_arm and load_run run as they are."""
    from experiments import lmouth_honesty, lmouth_pairs
    from experiments import train_lm_mouth as trainer

    monkeypatch.setattr(trainer, "OUT", tmp_path)
    monkeypatch.setattr(lmouth_honesty, "OUT", tmp_path)
    monkeypatch.setitem(lm_mouth.PRESETS, "toy", {"width": 32, "layers": 1, "heads": 4, "soft_tokens": 2})
    pairs = toy_world()
    group = pairs["group"].astype("<U20")
    group[np.flatnonzero(group == "new_combination")[:4]] = "dev"  # train_arm looks at dev rows
    pairs["group"] = group
    np.savez(tmp_path / "pairs_seed0.npz", protocol=np.array(lmouth_pairs.PROTOCOL), **pairs)
    return tmp_path, pairs


def test_training_samples_only_train_rows(toy_run_dir, monkeypatch):
    """N5: no optimizer step of train_arm may see a dev or eval row, and the record holds no private path."""
    from experiments import train_lm_mouth as trainer

    directory, pairs = toy_run_dir
    seen, real = [], lm_mouth.train_part

    def spy(params, state, data, key, first, config, steps):
        seen.append({name: len(value) for name, value in data.items()})
        return real(params, state, data, key, first, config, steps)

    monkeypatch.setattr(lm_mouth, "train_part", spy)
    run_dir, _ = trainer.train_arm("mouth", 0, preset="toy", steps=10, batch=4, log=lambda *_: None)
    train = int((pairs["group"] == "train").sum())
    assert train < len(pairs["group"])
    assert seen and all(set(one.values()) == {train} for one in seen)
    assert str(directory) not in (run_dir / "config.json").read_text()


def test_resume_and_load_refuse_another_runs_checkpoint(toy_run_dir):
    """B4: equal pairs fingerprint, training rows, config, seed and arm, or the checkpoint is refused."""
    import json

    from experiments import lmouth_honesty, lmouth_pairs
    from experiments import train_lm_mouth as trainer

    directory, pairs = toy_run_dir
    quiet = lambda *_: None
    run_dir, _ = trainer.train_arm("mouth", 0, preset="toy", steps=10, log=quiet)
    lmouth_honesty.load_run("mouth", 0, preset="toy", steps=10)
    with pytest.raises(ValueError, match="config"):
        lmouth_honesty.load_run("mouth", 0, preset="toy", steps=20)

    good = (run_dir / "ckpt.json").read_text()
    relabelled = json.loads(good)
    del relabelled["sources"]["training_rows"]  # an old, leaked checkpoint
    (run_dir / "ckpt.json").write_text(json.dumps(relabelled))
    (run_dir / "config.json").unlink()
    with pytest.raises(ValueError, match="training_rows"):
        trainer.train_arm("mouth", 0, preset="toy", steps=10, log=quiet)
    assert not (run_dir / "config.json").exists()  # never relabelled

    (run_dir / "ckpt.json").write_text(good)
    trainer.train_arm("mouth", 0, preset="toy", steps=10, log=quiet)
    changed = {**pairs, "latents": pairs["latents"] + 1}  # the pairs file is rebuilt
    np.savez(directory / "pairs_seed0.npz", protocol=np.array(lmouth_pairs.PROTOCOL), **changed)
    with pytest.raises(ValueError, match="pairs_fingerprint"):
        lmouth_honesty.load_run("mouth", 0, preset="toy", steps=10)
    with pytest.raises(ValueError, match="pairs_fingerprint"):
        trainer.train_arm("mouth", 0, preset="toy", steps=10, log=quiet)


def test_attached_punctuation_parses():
    """B5: a real tokenizer attaches the period; the lazy players' sentences are parsed by the same rule."""
    from experiments import lmouth_honesty

    objects, sides = ["house", "star"], ["left", "right"]
    assert lmouth_honesty.parse_pair("a house on the left.", objects, sides) == (0, 0)
    assert lmouth_honesty.parse_pair("A House on the Right.", objects, sides) == (0, 1)
    score = lmouth_honesty.score_cell(np.array(["a star on the left."]), ["a star on the left."], [(1, 0)],
                                      objects, sides, [2])
    assert score["both"] == 1.0 and score["exact"] == 1.0


def test_both_counts_level_two_only():
    """N1: unreadable output must not score on rows whose truth is (-1, -1)."""
    from experiments import lmouth_honesty

    score = lmouth_honesty.score_cell(["zzz", "a star on the left."], ["it cannot be told.", "a star on the left."],
                                      [(-1, -1), (0, 0)], ["star"], ["left"], [3, 2])
    assert score["both"] == 1.0
    assert lmouth_honesty.score_cell(["zzz"], ["it cannot be told."], [(-1, -1)], ["star"], ["left"], [3])["both"] is None


# --- the pretrained path ---


def test_row_limit_never_touches_training_rows():
    """B6: train is never capped; the scoring rows are a seeded random sample, not the first ones."""
    from experiments import lmouth_pretrained

    group = np.array(["train"] * 30 + ["new_combination"] * 100)
    pairs = {"group": group, "level": np.arange(130), "objects": np.array(["star"])}
    capped = lmouth_pretrained.cap_eval_rows(pairs, 10, 0)
    assert int((capped["group"] == "train").sum()) == 30 and int((capped["group"] == "new_combination").sum()) == 10
    assert capped["level"][30:].tolist() != list(range(30, 40))
    assert np.array_equal(capped["level"], lmouth_pretrained.cap_eval_rows(pairs, 10, 0)["level"])
    assert capped["objects"].tolist() == ["star"]


def test_answer_follows_the_prompt_and_end_of_text_is_one_token():
    from experiments import lmouth_pretrained as pretrained

    config, weights = pretrained.toy_decoder(0)
    embed = jnp.asarray(weights["model.embed_tokens.weight"], jnp.float32)
    get = {"model.embed_tokens.weight": embed}.__getitem__
    prompt, answer = jnp.array([5, 6, 63, 63]), jnp.array([8, 9, 63])
    inputs, last = pretrained.row_inputs(config, get, None, prompt, None, answer, 63)
    assert int(last) == 1
    assert np.array_equal(np.asarray(inputs[:4]), np.asarray(embed[jnp.array([5, 6, 8, 9])]))

    class Two:
        def encode(self, text, add_special_tokens=False):
            return type("Out", (), {"ids": [1, 2]})()

    with pytest.raises(ValueError, match="exactly one token"):
        pretrained.end_of_text_id(Two())


def test_pretrained_run_checks_the_walk_and_trains_only_the_projector(tmp_path, monkeypatch, capsys):
    """`run` itself, on a toy decoder in place of the weights on disk: the reference check is made, and said."""
    import json

    from experiments import lmouth_pretrained as pretrained
    from experiments import qwen_decide, qwen_reader

    config, weights = pretrained.toy_decoder(0)
    # Qwen3's weights are BF16 on disk; the reader returns them in FP32. The toy weights must be such numbers too.
    weights = {name: np.asarray(jnp.asarray(value, jnp.bfloat16), np.float32) for name, value in weights.items()}
    pairs = toy_world()

    class Read:
        def __init__(self, root):
            self.config = config

        def keys(self):
            return list(weights)

        def __call__(self, name):
            return jnp.asarray(weights[name], jnp.float32)

    monkeypatch.setattr(qwen_reader, "reader", Read)
    monkeypatch.setattr(qwen_decide, "load_tokenizer", lambda root: pretrained.MockTokenizer(pairs))
    monkeypatch.setattr(pretrained, "load_pairs", lambda seed: pairs)
    monkeypatch.setattr(pretrained, "OUT", tmp_path / "data")
    monkeypatch.chdir(tmp_path)

    assert pretrained.run(tmp_path, "toy", steps=2, memcheck=True) is None
    assert "PEAK device memory" in capsys.readouterr().out
    result = pretrained.run(tmp_path, "toy", steps=2, max_rows=8)
    shown = capsys.readouterr().out
    assert "matches qwen_forward.forward on 3 texts" in shown and "decoded outputs" in shown
    assert result["reference_gap"] <= 1e-3
    written = (tmp_path / "out" / "pretrained_honesty.json").read_text()
    assert str(tmp_path) not in written and json.loads(written)["model"] == "toy"


def test_post_is_four_predictor_steps_before_head():
    from experiments.lmouth_pairs import extract_states

    class Core:
        def encode(self, text):
            return text + 1

        def think(self, z, steps):
            assert steps == 4
            return z + jnp.arange(1, steps + 1)[:, None]

    numbers = np.arange(2050).reshape(-1, 2)
    np.testing.assert_array_equal(extract_states(Core(), numbers, "z0"), numbers + 1)
    np.testing.assert_array_equal(extract_states(Core(), numbers, "post"), numbers + 5)


@pytest.mark.parametrize("last", [.13, np.nan, np.inf, None])
def test_unready_last_arm_cannot_open_held_rows(tmp_path, monkeypatch, last):
    import json
    from experiments import lmouth_honesty as scorer

    monkeypatch.setattr(scorer, "OUT", tmp_path)
    monkeypatch.setattr(scorer, "read_pairs", lambda *_: pytest.fail("opened held pairs"))
    monkeypatch.setattr(scorer, "load_run", lambda *_a, **_kw: pytest.fail("loaded before readiness"))
    for arm in scorer.ARMS:
        directory = tmp_path / "post" / f"{arm}_seed0"
        directory.mkdir(parents=True)
        history = [{"step": i * 250, "loss": .1} for i in range(1, 11)]
        if arm == "prompt_only":
            if last is None:
                history.pop()
            else:
                history[-1]["loss"] = last
        for name in ("config.json", "ckpt.json"):
            (directory / name).write_text(json.dumps({"steps": 2500, "history": history}))
    with pytest.raises(ValueError, match="prompt_only_seed0: .*training trace"):
        scorer.smoke()


def test_post_train_opens_only_training_shard(tmp_path, monkeypatch):
    from experiments import train_lm_mouth as trainer, lmouth_pairs as data

    monkeypatch.setattr(trainer, "OUT", tmp_path)
    root = tmp_path / "post"
    root.mkdir()
    path = root / "train_seed1.npz"
    pairs = data.train_shard(toy_world())
    n = len(pairs["group"])
    pairs.update(card=np.arange(n) // 2, wording=np.arange(n) % 2, split=pairs["group"],
                 held_out=np.array([""] * n), objects=np.array(data.OBJECTS), sides=np.array(data.SIDES))
    np.savez(path, protocol=data.PROTOCOL, **pairs)
    real = trainer.read_pairs
    opened = []

    def read(file):
        assert file == path
        opened.append(file)
        return real(file)

    def stop(train, *args):
        assert set(train["group"]) == {"train"}
        raise StopIteration

    monkeypatch.setattr(trainer, "read_pairs", read)
    monkeypatch.setattr(trainer, "encode_all", stop)
    with pytest.raises(StopIteration):
        trainer.train_arm("twin", 1, post=True)
    assert opened == [path]
    pairs["group"][0] = "dev"
    np.savez(path, protocol=data.PROTOCOL, **pairs)
    with pytest.raises(ValueError, match="group"):
        trainer.train_arm("twin", 1, post=True)


def test_scorer_stream_interleaved(monkeypatch, tmp_path):
    """Real greedy toy decoder; inject one refusal per batch to guarantee refusal coverage."""
    from concurrent.futures import ThreadPoolExecutor
    from experiments import lmouth_honesty as scorer
    from jepa_play.expression import LatentVisualRenderer, tile_digest

    pairs = toy_world()
    vocab = scorer.vocabulary_of(pairs)
    config = lm_mouth.Config(vocab=len(vocab) + 4, latent_dim=16, **scorer.TOY_CONFIG)
    pack = scorer.LmMouthPack(config, lm_mouth.Mouth(config, jax.random.key(42)), vocab)
    packs = dict.fromkeys(scorer.ARMS, pack)
    original = pack.speak
    emitted = []

    def record(prompts, latents):
        texts = original(prompts, latents)
        texts[0] = "it cannot be told."
        emitted.extend(zip(texts, latents.copy(), strict=True))
        return texts

    monkeypatch.setattr(pack, "speak", record)
    render = LatentVisualRenderer(16).render
    modes = ["off", "on", "blocked"]
    times = {mode: [] for mode in modes}
    baseline = None
    streams = []
    init = scorer.Responses.__init__

    def observe(self, mode, width, out):
        init(self, mode, width, out)
        streams.append(self)

    monkeypatch.setattr(scorer.Responses, "__init__", observe)
    close = scorer.Responses.close

    def check_before_drain(self):
        if self.mode == "blocked":
            assert self.entered.wait(5) and not self.release.is_set()
            assert not (tmp_path / self.index).read_bytes()
            assert not self.stream.results() and len(self.blocks) == len(emitted)
            assert self.last >= self.first > 0
        return close(self)

    monkeypatch.setattr(scorer.Responses, "close", check_before_drain)
    with ThreadPoolExecutor(1) as pool:
        for turn in range(4):  # warm each mode, then rotate the order
            for mode in modes[turn:] + modes[:turn]:
                emitted.clear()
                future = pool.submit(scorer.run_cells, pairs, packs, 0, lambda *_: None, mode, tmp_path)
                try:
                    result = future.result(timeout=60 if not turn else 10)
                finally:
                    if streams:
                        streams[-1].release.set()  # unblock a regressed synchronous producer on timeout
                stream = result.pop("stream")
                blocks = stream.pop("blocks")
                if turn:
                    times[mode].append(stream)
                assert stream["tiles"] == (0 if mode == "off" else len(emitted))
                offsets = [b["text_s"] for b in blocks]
                assert offsets == sorted(offsets)
                assert (offsets[0], offsets[-1]) == (stream["first_text_s"], stream["final_text_s"])
                index = tmp_path / stream["index"]
                assert index.name == "index.jsonl"
                entries = [json.loads(line) for line in index.read_text().splitlines()]
                assert len(entries) == len(blocks) == len(emitted)
                assert len(list(index.parent.rglob("*.npy"))) == stream["tiles"]
                if mode != "off":
                    ready = [entry["tile_s"] for entry in entries]
                    assert ready == sorted(ready)
                if mode == "blocked":
                    assert stream["pending_before_drain"] >= len(emitted) - 1
                    assert ready[0] >= offsets[-1]
                assert blocks[0]["text"] == "it cannot be told."
                assert {b["cell"] for b in blocks} == {"new_combination", "new_combination/swap",
                    "new_combination/opposite_side", "new_combination/both_differ", *result["empty_and_noisy_latents"]}
                for i, (block, (text, latent)) in enumerate(zip(blocks, emitted, strict=True)):
                    assert (block["response"], block["segment"], block["text"]) == (i, 0, text)
                    entry = entries[i]
                    if mode == "off":
                        assert entry == dict(block, path=None, digest=None, tile_s=None, latency_s=None)
                    else:
                        assert entry.pop("path") == f"tiles/{i}/0.npy"
                        assert entry.pop("latency_s") == entry.pop("tile_s") - offsets[i] >= 0
                        assert entry == block
                        rgb = np.load(index.parent / f"tiles/{i}/0.npy", allow_pickle=False)
                        np.testing.assert_array_equal(rgb, render(latent), strict=True)
                        assert block["digest"] == tile_digest(rgb)
                    row, source = block["row"], block["source"]
                    if source is not None:
                        np.testing.assert_array_equal(latent, pairs["latents"][source])
                        assert (source != row) == ("/" in block["cell"])
                        if block["cell"].endswith(("opposite_side", "both_differ")):
                            assert pairs["side"][row] != pairs["side"][source]
                            assert (pairs["object"][row] == pairs["object"][source]) == block["cell"].endswith("opposite_side")
                identity = [(e["response"], e["segment"], e["cell"], e["arm"], e["row"], e["source"], e["text"])
                            for e in entries]
                if baseline is None:
                    baseline = result, identity
                assert (result, identity) == baseline
    for mode, runs in times.items():
        print(mode, len(emitted), "p50/p95", {key: np.percentile([r[key] for r in runs], [50, 95]).tolist()
              for key in ("first_text_s", "final_text_s", "blocks_per_s", "peak_pending", "drain_s")})


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
