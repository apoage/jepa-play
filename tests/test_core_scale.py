"""The scaled core on the CPU: preset counts, shapes, a short fit, a kill and resume, the 8-bit export."""
import argparse
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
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
ROOT = Path(__file__).resolve().parents[1]
DATA = {"train.npz": "a"}  # a stand-in fingerprint for the checkpoint tests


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


def test_a_save_and_load_gives_the_same_next_step(tmp_path):
    """In process, FP32. The real kill is test_a_killed_trainer_resumes_to_the_same_weights."""
    config = replace(SMALL, dropout=0.0, bf16=False)
    data = row_data(32, [f"answer {i}" for i in range(6)], SMALL.dim)

    def part(params, opt, first, steps):
        return core_scale.train_part(params, opt, data, KEY, first, config, steps, batch_size=8)

    uncut, _, uncut_losses = part(*core_scale.start(config, KEY), 0, 12)
    params, opt = core_scale.start(config, KEY)
    params, opt, _ = part(params, opt, 0, 5)
    trainer.save_checkpoint(tmp_path, 5, params, opt, config, 0, 8, DATA, {"loss": None})
    params, opt, _ = part(params, opt, 5, 4)
    trainer.save_checkpoint(tmp_path, 9, params, opt, config, 0, 8, DATA, {"loss": None})
    params, opt, step, _ = trainer.load_checkpoint(tmp_path, config, 0, 8, DATA)
    assert step == 9  # the newest, not the first
    params, opt, losses = part(params, opt, 9, 3)
    np.testing.assert_allclose(np.asarray(losses), np.asarray(uncut_losses)[9:], atol=1e-6)
    for x, y in zip(jax.tree.leaves(uncut), jax.tree.leaves(params)):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), atol=1e-6)


def test_a_checkpoint_is_written_whole_and_only_the_newest_stay(tmp_path):
    config = replace(SMALL, dropout=0.0)
    params, opt = core_scale.start(config, KEY)
    for step in (5, 9, 12):
        path = trainer.save_checkpoint(tmp_path, step, params, opt, config, 0, 8, DATA, {"loss": None}, keep=2)
        assert path.name == f"ckpt_{step:08d}.npz" and not list(tmp_path.glob("*.tmp"))
    assert [p.name for p in sorted(tmp_path.iterdir())] == ["ckpt_00000009.json", "ckpt_00000009.npz",
                                                            "ckpt_00000012.json", "ckpt_00000012.npz"]
    trainer.save_checkpoint(tmp_path, 20, params, opt, config, 0, 8, DATA, {"loss": None}, keep=0)
    assert trainer.step_of(trainer.newest_checkpoint(tmp_path)) == 20 and len(trainer.newest_checkpoints(tmp_path)) == 3


def test_an_unreadable_newest_checkpoint_is_skipped_on_resume(tmp_path):
    config = replace(SMALL, dropout=0.0)
    params, opt = core_scale.start(config, KEY)
    trainer.save_checkpoint(tmp_path, 5, params, opt, config, 0, 8, DATA, {"loss": None}, keep=0)
    trainer.save_checkpoint(tmp_path, 9, params, opt, config, 0, 8, DATA, {"loss": None}, keep=0)
    newest = trainer.newest_checkpoint(tmp_path)
    newest.write_bytes(newest.read_bytes()[: len(newest.read_bytes()) // 3])  # a stop inside a write
    _, _, step, _ = trainer.load_checkpoint(tmp_path, config, 0, 8, DATA)
    assert step == 5  # the whole one, with a warning on stdout
    with pytest.raises(trainer.CheckpointMismatch):
        trainer.load_checkpoint(tmp_path, config, 1, 8, DATA)  # another seed is never skipped, it is refused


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
        heads=4, thinking=None, dropout=None, temperature=None, sigreg_weight=None, goal_rule="drift", fresh=False)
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


# --- the changes asked by review M1R ---


def trainer_args(corpus, ckpts, **changes):
    values = dict(corpus=str(corpus), preset=None, loss="mse", precision="fp32", seed=0, batch=8, steps=4, hours=None,
                  ckpt_dir=str(ckpts), ckpt_minutes=0.0, chunk=2, slots=64, width=64, depth=2, rate=None,
                  weight_decay=None, heads=4, thinking=None, dropout=None, temperature=None, sigreg_weight=None,
                  goal_rule="smoke", fresh=False)
    return argparse.Namespace(**{**values, **changes})


def matmul_dtypes(jaxpr):
    """The operand dtypes of every matrix product of a jaxpr, inside scans and custom rules too."""
    for eq in jaxpr.eqns:
        if eq.primitive.name in ("dot_general", "conv_general_dilated"):
            yield tuple(str(v.aval.dtype) for v in eq.invars[:2])
        for value in eq.params.values():
            for one in value if isinstance(value, (tuple, list)) else (value,):
                inner = getattr(one, "jaxpr", one)
                if hasattr(inner, "eqns"):
                    yield from matmul_dtypes(inner)


def training_matmuls(config):
    """The matrix products of one forward and backward of the trainer's loss, with a text and a picture row."""
    batch = {"tokens": jnp.array([[4, 5, 6], [7, 8, 0]]), "pictures": jnp.ones((2, config.dim), jnp.float32),
             "is_picture": jnp.array([False, True]), "answer_id": jnp.array([0, 1]),
             "targets": jnp.ones((2, config.outputs), jnp.float32)}

    def loss_fn(p):
        model = core_scale.with_parameters(config, core_scale.cast_for_compute(p, config.bf16))
        return core_scale.loss_of(model, config, batch, KEY)

    params = core_scale.start(config, KEY)[0]
    return list(matmul_dtypes(jax.make_jaxpr(jax.value_and_grad(loss_fn))(params).jaxpr))


def test_bf16_means_no_fp32_matmul_in_the_core():
    config = replace(SMALL, dropout=0.1)
    products = training_matmuls(config)
    assert len(products) > 20 and set(products) == {("bfloat16", "bfloat16")}
    assert set(training_matmuls(replace(config, bf16=False))) == {("float32", "float32")}
    # InfoNCE's similarity table is the loss, not the core: exactly its own products run in FP32.
    ids, ones = jnp.array([0, 1]), jnp.ones((2, config.outputs), jnp.float32)
    loss_only = list(matmul_dtypes(jax.make_jaxpr(jax.value_and_grad(
        lambda g: core_scale.info_nce(g, ones, ids, 0.1)))(ones).jaxpr))
    products = training_matmuls(replace(config, arm="infonce"))
    assert [p for p in products if p != ("bfloat16", "bfloat16")] == loss_only and loss_only


def test_drift_scores_in_the_scaled_space():
    from experiments import quantized_drift as drift

    rng = np.random.default_rng(0)
    teacher = (10.0 + rng.standard_normal((6, 16))).astype(np.float32)  # far from 0, so the space matters

    def split(ids):
        ids = np.asarray(ids, np.int32)
        return {"answer_id": ids, "answer_vec": teacher[ids], "tokens": np.zeros((len(ids), 2), np.int32),
                "level": ids * 0, "label_kind": ids * 0, "form_id": ids * 0}

    data = {"meta": {"dim": 16}, "answers": list("abcdef"),
            "splits": {"train": split(range(5)), "dev": split([0, 1, 2, 3, 4, 5])}}  # answer 5 is not in train
    targets, mean, scale, _ = trainer.answer_targets(data)
    candidates, ids = drift.dev_candidates(data)
    np.testing.assert_allclose(candidates[:5], targets[:5], atol=1e-6)
    np.testing.assert_allclose(candidates[5], (teacher[5] - mean) * scale, rtol=1e-5)
    perfect = candidates.copy()  # a core that gives exactly what it was trained to give
    rows = drift.drift_report(replace(SMALL, arm="mse"), perfect, perfect, data["splits"]["dev"], candidates, ids)
    assert rows[0]["top1_fp32"] == 1.0 and rows[0]["cosine_fp32"] == pytest.approx(1.0, abs=1e-5)


def test_only_checkpoint_names_are_checkpoints_and_exports_go_elsewhere(tmp_path):
    corpus, ckpts = tiny_corpus(tmp_path / "corpus"), tmp_path / "ckpts"
    trainer.train(trainer_args(corpus, ckpts))
    newest = trainer.newest_checkpoint(ckpts)
    (ckpts / "ckpt_00000009.int8.npz").write_bytes(b"an export somebody put here")
    assert trainer.newest_checkpoint(ckpts) == newest
    assert trainer.train(trainer_args(corpus, ckpts, steps=4))["resumed_from_step"] == 4  # resume still works
    assert (ckpts / "ckpt_00000009.int8.npz").exists()  # and pruning leaves it alone
    out = quantize.default_export_path(newest)
    assert out.parent == tmp_path.resolve() / "ckpts-export" and ckpts.resolve() not in out.parents


def test_fresh_refuses_a_directory_with_checkpoints(tmp_path):
    corpus, ckpts = tiny_corpus(tmp_path / "corpus"), tmp_path / "ckpts"
    trainer.train(trainer_args(corpus, ckpts, fresh=True))  # an empty place is fine
    before = {p.name: p.read_bytes() for p in ckpts.iterdir()}
    with pytest.raises(ValueError, match="fresh"):
        trainer.train(trainer_args(corpus, ckpts, fresh=True, steps=2))
    assert {p.name: p.read_bytes() for p in ckpts.iterdir()} == before


def test_a_resume_with_another_batch_or_other_data_is_refused(tmp_path):
    corpus, ckpts = tiny_corpus(tmp_path / "corpus"), tmp_path / "ckpts"
    trainer.train(trainer_args(corpus, ckpts))
    with pytest.raises(trainer.CheckpointMismatch, match="batch"):
        trainer.train(trainer_args(corpus, ckpts, batch=4))
    tiny_corpus(corpus, seed=4)  # same shapes, other rows
    with pytest.raises(trainer.CheckpointMismatch, match="train.npz"):
        trainer.train(trainer_args(corpus, ckpts))


def test_a_reused_export_must_match_the_request(tmp_path):
    from experiments import quantized_drift as drift

    corpus, ckpts = tiny_corpus(tmp_path / "corpus"), tmp_path / "ckpts"
    trainer.train(trainer_args(corpus, ckpts))
    args = dict(corpus=str(corpus), checkpoint=str(trainer.newest_checkpoint(ckpts)), out=None, strict=False)
    drift.main(argparse.Namespace(**args, fp32=[]))
    drift.main(argparse.Namespace(**args, fp32=[]))  # the same request reuses it
    assert (tmp_path / "ckpts-export" / "ckpt_00000004.int8.drift.json").exists()
    with pytest.raises(ValueError, match="keep_fp32"):
        drift.main(argparse.Namespace(**args, fp32=["step", "head"]))
    checkpoint = Path(args["checkpoint"])
    checkpoint.write_bytes(checkpoint.read_bytes() + b"x")  # another fit under the same name
    with pytest.raises((ValueError, OSError), match="sha256"):
        drift.main(argparse.Namespace(**args, fp32=[]))


def test_slots_reach_the_table_and_no_id_is_clamped(tmp_path):
    corpus = tiny_corpus(tmp_path / "corpus")
    data = trainer.load_corpus(corpus, slots=128)
    assert trainer.build_config(trainer_args(corpus, tmp_path, slots=128), data).vocab == 128
    with np.load(corpus / "train.npz") as file:
        arrays = {key: file[key] for key in file.files}
    arrays["tokens"] = arrays["tokens"].copy()
    arrays["tokens"][0, 0] = 64
    np.savez(corpus / "train.npz", **arrays)
    with pytest.raises(ValueError, match="slots"):
        trainer.load_corpus(corpus, slots=64)
    with pytest.raises(ValueError, match="word table"):
        core_scale.run(core_scale.Core(SMALL, KEY), np.array([[SMALL.vocab]]), np.zeros((1, SMALL.dim)), np.zeros(1), 1)


def test_unknown_is_an_empty_place():
    model = core_scale.Core(SMALL, KEY)
    # not a constant shift: the layer norms would hide that
    other = eqx.tree_at(lambda m: m.words, model, model.words.at[3].set(5.0 * jax.random.normal(KEY, (SMALL.width,))))
    tokens, picture = jnp.array([5, 3, 7]), jnp.zeros(SMALL.dim, jnp.float32)
    z = model.encode(tokens, picture, jnp.bool_(False))
    np.testing.assert_array_equal(z, other.encode(tokens, picture, jnp.bool_(False)))
    np.testing.assert_allclose(z, model.encode(jnp.array([5, 1, 7]), picture, jnp.bool_(False)), atol=1e-6)


def test_the_scoring_rule_and_the_loaded_fingerprint_are_written(tmp_path, monkeypatch):
    corpus, ckpts = tiny_corpus(tmp_path / "corpus"), tmp_path / "ckpts"
    loaded = trainer.fingerprint(corpus)
    monkeypatch.setattr(trainer, "fingerprint", lambda *a, **k: pytest.fail("hashed again after the load"))
    summary = trainer.train(trainer_args(corpus, ckpts))
    assert "the last checkpoint at `steps_planned` is scored" in trainer.__doc__
    assert summary["scoring_rule"] == "the last checkpoint at steps_planned is scored" and summary["finished"]
    assert summary["data"]["fingerprint"] == loaded and "the last checkpoint" in (ckpts / "config.json").read_text()


def test_an_empty_goal_rule_is_refused(tmp_path):
    with pytest.raises(ValueError, match="goal-rule"):
        trainer.train(trainer_args(tmp_path, tmp_path, goal_rule="  "))
    done = subprocess.run([sys.executable, "-m", "experiments.train_core_scale", "--corpus", str(tmp_path), "--loss", "mse"],
                          cwd=ROOT, capture_output=True, text=True, env={**os.environ, "JAX_PLATFORMS": "cpu"})
    assert done.returncode == 2 and "--goal-rule" in done.stderr


def test_a_stop_between_the_two_files_leaves_no_half_checkpoint(tmp_path, monkeypatch):
    params, opt = core_scale.start(SMALL, KEY)
    real, calls = os.replace, []

    def stop_at_the_second_rename(*args):
        calls.append(args)
        if len(calls) == 2:
            raise KeyboardInterrupt
        real(*args)

    monkeypatch.setattr(os, "replace", stop_at_the_second_rename)
    with pytest.raises(KeyboardInterrupt):
        trainer.save_checkpoint(tmp_path, 5, params, opt, SMALL, 0, 8, DATA, {"loss": None})
    assert all(path.with_suffix(".json").exists() for path in trainer.newest_checkpoints(tmp_path))


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_a_killed_trainer_resumes_to_the_same_weights(tmp_path, precision):
    """A real process, SIGKILL, the same command again: the weights of an uncut run."""
    corpus = tiny_corpus(tmp_path / "corpus")

    def command(ckpts):
        return [sys.executable, "-m", "experiments.train_core_scale", "--corpus", str(corpus), "--preset", "none",
                "--width", "64", "--depth", "2", "--heads", "4", "--slots", "64", "--loss", "mse", "--precision", precision,
                "--batch", "8", "--steps", "1500", "--chunk", "10", "--ckpt-minutes", "0", "--goal-rule", "test",
                "--ckpt-dir", str(ckpts)]

    # NPROC keeps XLA's thread pools small: a child next to the pytest process can exceed a task limit of 1024.
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "NPROC": "4"}
    uncut, cut = tmp_path / "uncut", tmp_path / "cut"
    subprocess.run(command(uncut), cwd=ROOT, env=env, check=True, capture_output=True, timeout=600)
    process = subprocess.Popen(command(cut), cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 600
    while not trainer.newest_checkpoint(cut) and process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.005)
    process.kill()
    assert process.wait() == -signal.SIGKILL, "the fit ended before the kill"
    assert trainer.step_of(trainer.newest_checkpoint(cut)) < 1500
    again = subprocess.run(command(cut), cwd=ROOT, env=env, check=True, capture_output=True, text=True, timeout=600)
    assert "resumed from" in again.stdout
    with np.load(uncut / "ckpt_00001500.npz") as a, np.load(cut / "ckpt_00001500.npz") as b:
        assert a.files == b.files
        for name in a.files:
            np.testing.assert_array_equal(a[name], b[name])
