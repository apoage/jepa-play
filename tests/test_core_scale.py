"""The scaled core on the CPU: preset counts, shapes, a short fit, a kill and resume, the 8-bit export."""
import argparse
import io
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import make_corpus, train_core_scale as trainer
from jepa_play import core_scale, quantize

SMALL = core_scale.Config(width=64, depth=2, heads=4, state=48, thinking=2, dropout=0.0, vocab=64, dim=16,
                          outputs=16, steps=20, rate=3e-3, weight_decay=0.0)
KEY = jax.random.key(0)


def device_data(train, answers, dim):
    """What train_part samples from, as the trainer prepares it."""
    targets, _, _, _ = trainer.answer_targets({"meta": {"dim": dim}, "answers": answers, "splits": {"train": train}})
    return {
        "tokens": jnp.asarray(train["tokens"], jnp.int32), "pictures": jnp.asarray(train["input_vec"], jnp.float32),
        "is_picture": jnp.asarray(train["input_kind"], bool), "answer_id": jnp.asarray(train["answer_id"], jnp.int32),
        "targets": jnp.asarray(targets, jnp.float32), "n": jnp.asarray([len(train["tokens"])], jnp.int32),
    }


def row_data(rows, answers, dim):
    """A small hand-made training table: two texts, six answers, no pictures."""
    train = {"tokens": np.resize(jnp.array([[4, 5, 6, 7], [8, 9, 0, 0]]), (rows, 4)).astype(np.int32),
             "input_vec": np.zeros((rows, dim), np.float32), "input_kind": np.zeros(rows, np.int8),
             "answer_id": np.resize(np.arange(len(answers)), rows).astype(np.int32),
             "answer_vec": np.random.default_rng(0).standard_normal((rows, dim)).astype(np.float32)}
    return device_data(train, np.asarray(answers), dim)


def tiny_corpus(directory, seed=3, n_train=48, n_dev=16, dim=16):
    """A written corpus in SPEC-corpus v0 format, plus an eval_* file the reader must never open."""
    make_corpus.write_corpus(make_corpus.make_corpus(seed, n_train, n_dev, dim), directory)
    (Path(directory) / "eval_known.npz").write_bytes(b"garbage that no one may open")  # loader must not read this
    return directory


@pytest.mark.parametrize("name,target", [("s16m", 16_000_000), ("s64m", 64_000_000), ("s250m", 250_000_000)])
def test_preset_counts_are_within_five_percent(name, target):
    config = core_scale.preset_config(name)
    count = core_scale.param_count(config)
    assert abs(count - target) <= 0.05 * target, f"{name}: {count:,} against {target:,}"


def test_param_count_matches_the_built_model():
    shapes = eqx.filter_eval_shape(core_scale.Core, SMALL, KEY)
    built = sum(int(np.prod(x.shape)) for x in jax.tree.leaves(shapes) if isinstance(x, jax.ShapeDtypeStruct))
    assert built == core_scale.param_count(SMALL)


def test_text_and_picture_share_the_encoder_and_padding_changes_nothing():
    model = core_scale.Core(SMALL, KEY)
    text = jnp.array([5, 6, 7, 8])
    picture = jnp.asarray(np.random.default_rng(0).standard_normal(SMALL.dim), jnp.float32)
    z = model.encode(text, jnp.zeros(SMALL.dim, jnp.float32), jnp.bool_(False))
    np.testing.assert_allclose(z, model.encode(jnp.array([5, 6, 7, 8, 0, 0]), jnp.zeros(SMALL.dim, jnp.float32), jnp.bool_(False)), atol=1e-5)
    assert jnp.abs(z - model.encode(jnp.array([8, 6, 7, 5]), jnp.zeros(SMALL.dim, jnp.float32), jnp.bool_(False))).max() > 1e-3
    with_picture = model.encode(text, picture, jnp.bool_(True))
    assert with_picture.shape == (SMALL.state,) and jnp.abs(with_picture - z).max() > 1e-3
    answer = model.answer(model.think(with_picture, SMALL.thinking)[-1])
    assert answer.shape == (SMALL.outputs,)


def test_the_predictor_shares_one_block_over_the_passes():
    model = core_scale.Core(SMALL, KEY)
    z = model.encode(jnp.array([5, 6, 7]), jnp.zeros(SMALL.dim, jnp.float32), jnp.bool_(False))
    np.testing.assert_allclose(model.think(z, 2)[-1], model.think(model.think(z, 1)[-1], 1)[-1], atol=1e-6)
    # K costs time, not parameters: the config of the same model with another K has the same count.
    assert core_scale.param_count(replace(SMALL, thinking=8)) == core_scale.param_count(SMALL)


def test_twenty_steps_of_the_smallest_preset_train_on_the_cpu():
    config = core_scale.preset_config("s16m", steps=20, dropout=0.0, vocab=64, dim=16, outputs=16, rate=3e-3, weight_decay=0.0)
    with tempfile.TemporaryDirectory() as tmp:
        data = trainer.load_corpus(tiny_corpus(tmp), slots=64)
    before, opt = core_scale.start(config, KEY)
    params, opt, losses = core_scale.train_part(before, opt, device_data(data["splits"]["train"], data["answers"], 16),
                                                KEY, 0, config, 20, batch_size=8)
    assert np.isfinite(np.asarray(losses)).all()
    moved = max(float(jnp.abs(x - y).max()) for x, y in zip(jax.tree.leaves(before), jax.tree.leaves(params)))
    assert moved > 0.0


def test_a_kill_and_resume_gives_the_same_next_step(tmp_path):
    config = replace(SMALL, dropout=0.0)
    data = row_data(32, [f"answer {i}" for i in range(6)], SMALL.dim)

    def part(params, opt, first, steps):
        return core_scale.train_part(params, opt, data, KEY, first, config, steps, batch_size=8)

    uncut, _, uncut_losses = part(*core_scale.start(config, KEY), 0, 12)
    params, opt = core_scale.start(config, KEY)
    params, opt, _ = part(params, opt, 0, 5)
    trainer.save_checkpoint(tmp_path, 5, params, opt, config, 0, {"loss": None})
    params, opt, _ = part(params, opt, 5, 4)
    trainer.save_checkpoint(tmp_path, 9, params, opt, config, 0, {"loss": None})
    params, opt, step, _ = trainer.load_checkpoint(tmp_path, config, 0)
    assert step == 9  # the newest, not the first
    params, opt, losses = part(params, opt, 9, 3)
    np.testing.assert_allclose(np.asarray(losses), np.asarray(uncut_losses)[9:], atol=1e-6)
    for x, y in zip(jax.tree.leaves(uncut), jax.tree.leaves(params)):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), atol=1e-6)


def test_a_checkpoint_is_written_whole_and_only_the_newest_stay(tmp_path):
    config = replace(SMALL, dropout=0.0)
    params, opt = core_scale.start(config, KEY)
    for step in (5, 9, 12):
        path = trainer.save_checkpoint(tmp_path, step, params, opt, config, 0, {"loss": None}, keep=2)
        assert path.name == f"ckpt_{step:08d}.npz" and not list(tmp_path.glob("*.tmp"))
    assert [p.name for p in sorted(tmp_path.iterdir())] == ["ckpt_00000009.json", "ckpt_00000009.npz",
                                                            "ckpt_00000012.json", "ckpt_00000012.npz"]
    trainer.save_checkpoint(tmp_path, 20, params, opt, config, 0, {"loss": None}, keep=0)
    assert trainer.step_of(trainer.newest_checkpoint(tmp_path)) == 20 and len(trainer.newest_checkpoints(tmp_path)) == 3


def test_an_unreadable_newest_checkpoint_is_skipped_on_resume(tmp_path):
    config = replace(SMALL, dropout=0.0)
    params, opt = core_scale.start(config, KEY)
    trainer.save_checkpoint(tmp_path, 5, params, opt, config, 0, {"loss": None}, keep=0)
    trainer.save_checkpoint(tmp_path, 9, params, opt, config, 0, {"loss": None}, keep=0)
    newest = trainer.newest_checkpoint(tmp_path)
    newest.write_bytes(newest.read_bytes()[: len(newest.read_bytes()) // 3])  # a stop inside a write
    _, _, step, _ = trainer.load_checkpoint(tmp_path, config, 0)
    assert step == 5  # the whole one, with a warning on stdout
    with pytest.raises(trainer.CheckpointMismatch):
        trainer.load_checkpoint(tmp_path, config, 1)  # another seed is never skipped, it is refused


def test_the_export_round_trips(tmp_path):
    params, _ = core_scale.start(replace(SMALL, dropout=0.0), KEY)
    entries = quantize.quantize_leaves(params)
    path = tmp_path / "export.npz"
    quantize.save_export(path, entries, config=SMALL)
    loaded = quantize.load_export(path, SMALL)
    for entry, leaf in zip(entries, jax.tree.leaves(loaded)):
        # the loader gives back exactly the values the export holds, in the order of the model
        np.testing.assert_array_equal(np.asarray(quantize.dequantize(entry)), np.asarray(leaf))
    for entry, (_, leaf) in zip(entries, jax.tree_util.tree_flatten_with_path(params)[0]):
        if entry["kind"] == "q":  # quantization error is bounded by half a step per row
            assert np.abs(np.asarray(leaf) - quantize.dequantize(entry)).max() <= entry["scale"].max() / 2
    kept = quantize.quantize_leaves(params, keep_fp32=("step", "head"))
    assert all(entry["kind"] == "f32" for entry in kept if "step" in entry["path"] or "head" in entry["path"])
    report = quantize.byte_report(entries)
    manual = sum(int(np.prod(e["shape"])) + e["shape"][0] * 4 if e["kind"] == "q" else int(np.prod(e["shape"])) * 4
                 for e in entries)
    assert report["bytes"] == manual and report["bytes"] < report["fp32_bytes"]


def test_the_corpus_reader_never_opens_an_eval_split(tmp_path):
    directory = tiny_corpus(tmp_path)
    data = trainer.load_corpus(directory, slots=64)
    assert list(data["splits"]) == ["train"]
    files = trainer.fingerprint(directory)
    assert "eval_known.npz" not in files and set(files) == set(trainer.fingerprint_files(("train",)))
    with pytest.raises(ValueError):
        trainer.load_corpus(directory, slots=64, splits=("train", "eval_known"))
    with pytest.raises(ValueError):
        trainer.load_corpus(directory, slots=3)  # the vocab does not fit the slots


def test_the_trainer_end_to_end_writes_checkpoints_and_a_summary(tmp_path):
    directory = tiny_corpus(tmp_path / "corpus")
    ckpts = tmp_path / "ckpts"
    args = argparse.Namespace(
        corpus=str(directory), preset=None, loss="mse", precision="bf16", seed=0, batch=8, steps=4, hours=None,
        ckpt_dir=str(ckpts), ckpt_minutes=0.0, chunk=2, slots=64, width=64, depth=2, rate=None, weight_decay=None,
        heads=4, thinking=None, dropout=None, temperature=None, sigreg_weight=None, goal_rule="smoke", fresh=False)
    summary = trainer.train(args)
    assert summary["steps_done"] == 4 and summary["data"]["eval_splits_opened"] == 0
    written = json.loads((ckpts / "config.json").read_text())
    assert written["goal_rule"] == "smoke" and written["loss"] == "mse" and written["steps_per_second"]
    assert "eval_known.npz" not in written["data"]["fingerprint"]
    assert trainer.newest_checkpoint(ckpts) is not None
    # the trainer keeps its own fingerprint in the summary and never touches eval_*
    assert set(written["data"]["fingerprint"]) == {"meta.json", "vocab.json", "answers.json", "train.npz"}


def test_the_drift_script_reports_cells(tmp_path):
    """The whole drift path on a tiny fit: export, load, run both models, cells with verdicts."""
    from experiments import quantized_drift as drift

    directory = tiny_corpus(tmp_path / "corpus")
    ckpts = tmp_path / "ckpts"
    args = argparse.Namespace(
        corpus=str(directory), preset=None, loss="mse", precision="fp32", seed=0, batch=8, steps=3, hours=None,
        ckpt_dir=str(ckpts), ckpt_minutes=0.0, chunk=3, slots=64, width=64, depth=2, rate=None, weight_decay=None,
        heads=4, thinking=None, dropout=None, temperature=None, sigreg_weight=None, goal_rule="", fresh=False)
    trainer.train(args)
    drift_args = argparse.Namespace(corpus=str(directory), checkpoint=str(trainer.newest_checkpoint(ckpts)),
                                    out=str(tmp_path / "export.npz"), fp32=[], slots=64, strict=False)
    captured = io.StringIO()
    old = sys.stdout
    sys.stdout = captured
    try:
        drift.main(drift_args)
    finally:
        sys.stdout = old
    report = json.loads((tmp_path / "export.drift.json").read_text())
    assert "all" in {row["cell"] for row in report["cells"]} and report["cells"][0]["rows"] > 0
    assert report["tolerances"] == {"flip_share": drift.FLIP_TOLERANCE, "top1_drop": drift.SCORE_TOLERANCE}
