"""The language-model mouth: shapes, the gradient barrier, segments, a short train, the toy honesty cells."""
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


def test_honesty_script_end_to_end_on_toy_vocabulary(capsys):
    """The four cells run and print on the toy world; the gates decide something without error."""
    from experiments import lmouth_honesty

    result = lmouth_honesty.toy(seed=0)
    shown = capsys.readouterr().out
    assert "GATE swap cell" in shown and "cell (d) zero" in shown
    # The toy world only holds train and new_combination rows; the smoke world holds all four cells.
    assert "new_combination" in result["cells"]
    assert "left out" in shown  # the empty cells are named, not silently dropped
    for arm in ("mouth", "twin", "prompt_only"):
        assert arm in result["cells"]["new_combination"]
        assert f"swap_{arm}" in result["cells"]["new_combination"]
    assert isinstance(result["gates"]["swap_cell_passed"], bool)
    assert set(result["empty_and_noisy_latents"]) == {"zero", "train_mean", "noise_half", "noise_full"}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_training_samples_only_train_rows(monkeypatch):
    """No optimizer step may see a dev or eval row."""
    from experiments import lmouth_honesty

    seen, real = [], lm_mouth.train_part

    def spy(params, state, data, key, first, config, steps):
        seen.append({name: len(value) for name, value in data.items()})
        return real(params, state, data, key, first, config, 1)

    monkeypatch.setattr(lm_mouth, "train_part", spy)
    pairs = lmouth_honesty.toy_pairs(0)
    lmouth_honesty.toy_run("mouth", pairs, 0)
    train = int((pairs["group"] == "train").sum())
    assert train < len(pairs["group"])
    assert seen and all(set(one.values()) == {train} for one in seen)
