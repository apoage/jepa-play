"""Teachers: the cache in any environment, the models only where they are installed.

The model tests need `.venv-teacher` and the weights (notes/teachers.md) and skip otherwise.
"""
import functools
import hashlib
import importlib.util
import json

import numpy as np
import pytest
from PIL import Image

from jepa_play import teachers

GEMMA, MINILM = "embeddinggemma-2", "minilm"

# The same input may land in batches with different padding. Largest allowed change per number.
BATCH_TOLERANCE = 2e-6

REFERENCE = teachers.DEFAULT_CACHE / "reference" / "embeddinggemma2_reference.npz"
REFERENCE_SHA256 = "33d1a10cc9af88a2c09fae2266b3e624c4f353c653c24da97f70d353d56d65f7"

# (sentence, paraphrase, unrelated)
TRIPLES = [
    ("A cat is sleeping on the sofa.", "The kitten naps on the couch.", "Interest rates rose again."),
    ("The train was two hours late.", "The train had a long delay.", "She paints with watercolours."),
    ("He cooked soup for dinner.", "For supper he made a broth.", "The satellite reached its orbit."),
]


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv(teachers.CACHE_VARIABLE, str(tmp_path))
    return tmp_path


# --- without any model ---


@pytest.fixture
def fake_minilm(cache, monkeypatch):
    """Count how often the model would run."""
    calls = []

    def compute(texts, batch_size):
        calls.append(texts)
        return np.full((len(texts), 384), len(calls), np.float32)

    monkeypatch.setattr(teachers, "_minilm_text", compute)
    return calls


def test_same_input_hits_the_cache(fake_minilm, cache):
    first, record = teachers.embed_text(MINILM, ["ball left"])
    again, record_again = teachers.embed_text(MINILM, ["ball left"])
    assert len(fake_minilm) == 1
    assert np.array_equal(first, again) and again.dtype == np.float32
    assert record == record_again and record["verified"] is False
    assert [p.suffix for p in cache.iterdir()] == [".npz"]


def test_other_content_misses_the_cache(fake_minilm):
    for texts in (["ab"], ["a", "b"], ["b", "a"]):
        teachers.embed_text(MINILM, texts)
    assert len(fake_minilm) == 3


@pytest.mark.parametrize("field", ["text_prefix", "revision", "model", "port_version"])
def test_changed_record_misses_the_cache(fake_minilm, monkeypatch, field):
    teachers.embed_text(MINILM, ["ball left"])
    changed = teachers.TEACHERS[MINILM] | {field: "something else"}
    monkeypatch.setitem(teachers.TEACHERS, MINILM, changed)
    teachers.embed_text(MINILM, ["ball left"])
    assert len(fake_minilm) == 2


def test_nan_is_refused_and_not_cached(cache, monkeypatch):
    bad = lambda texts, batch_size: np.full((1, 384), np.nan)
    monkeypatch.setattr(teachers, "_minilm_text", bad)
    with pytest.raises(RuntimeError, match="NaN"):
        teachers.embed_text(MINILM, ["ball left"])
    assert not list(cache.iterdir())


def test_unclear_input_is_refused(cache):
    with pytest.raises(TypeError, match="list"):
        teachers.embed_text(MINILM, "one string")
    with pytest.raises(TypeError, match="uint8"):
        teachers.embed_image(GEMMA, [np.zeros((32, 32), np.float32)])
    with pytest.raises(ValueError, match="text only"):
        teachers.embed_image(MINILM, [np.zeros((32, 32), np.uint8)])
    with pytest.raises(ValueError, match="unknown"):
        teachers.embed_text("bert", ["ball left"])


def test_grey_picture_becomes_rgb():
    grey = np.arange(6, dtype=np.uint8).reshape(2, 3)
    rgb = teachers._as_rgb(grey)
    assert rgb.shape == (2, 3, 3) and (rgb == grey[:, :, None]).all()
    assert np.array_equal(teachers._as_rgb(Image.fromarray(grey)), rgb)


# --- with the real models ---


@functools.cache
def missing(name):
    """Why the model cannot run here, or None."""
    module = {GEMMA: "meristax", MINILM: "eqx_zoo"}[name]
    if importlib.util.find_spec(module) is None:
        return f"{module} is not installed, run this in .venv-teacher"
    try:
        folder = teachers._snapshot(name)
    except OSError:  # huggingface_hub raises a FileNotFoundError when the cache has no copy
        return f"weights of {name} are not downloaded"
    return None if (folder / "model.safetensors").exists() else f"weights of {name} are missing"


def need(name):
    if missing(name):
        pytest.skip(missing(name))


@pytest.fixture(params=[GEMMA, MINILM])
def text_teacher(request, cache):
    need(request.param)
    return request.param


def test_no_pytorch_beside_the_models(text_teacher):
    assert importlib.util.find_spec("torch") is None


def test_text_vectors(text_teacher, monkeypatch, tmp_path):
    texts = [sentence for triple in TRIPLES for sentence in triple]
    texts.append("One much longer sentence, so that the others need padding. " * 3)
    vectors, record = teachers.embed_text(text_teacher, texts, batch_size=4)
    assert vectors.shape == (10, {GEMMA: 768, MINILM: 384}[text_teacher])
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)

    # A fresh cache folder, so both of these are really computed again.
    monkeypatch.setenv(teachers.CACHE_VARIABLE, str(tmp_path / "again"))
    again, _ = teachers.embed_text(text_teacher, texts, batch_size=4)
    assert np.array_equal(vectors, again)
    monkeypatch.setenv(teachers.CACHE_VARIABLE, str(tmp_path / "single"))
    single, _ = teachers.embed_text(text_teacher, texts, batch_size=1)
    print(f"{text_teacher} batch 4 against 1: {np.abs(vectors - single).max():.2e}")
    np.testing.assert_allclose(vectors, single, rtol=0, atol=BATCH_TOLERANCE)

    # Smoke test only: a wrong port could pass this.
    for sentence, paraphrase, unrelated in vectors[:9].reshape(3, 3, -1):
        assert sentence @ paraphrase > sentence @ unrelated + 0.1


def ball(rows, columns):
    picture = np.zeros((32, 32), np.uint8)
    picture[rows, columns] = 255
    return picture


def test_picture_vectors(cache):
    need(GEMMA)
    vectors, record = teachers.embed_image(GEMMA, [ball(slice(12, 20), slice(4, 12))])
    assert vectors.shape == (1, 768) and vectors.dtype == np.float32
    assert record["prefix"] == "" and record["image_soft_tokens"] == 280
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)


def test_picture_batches_and_repeats(monkeypatch, tmp_path):
    need(GEMMA)
    # A budget of 70 picture tokens instead of 280: the same code, about four times cheaper.
    monkeypatch.setattr(teachers, "IMAGE_SOFT_TOKENS", 70)
    left = ball(slice(12, 20), slice(4, 12))
    pictures = [left, left[:, ::-1], np.repeat(left, 2, axis=1)]  # the last one is 32 x 64
    results = []
    for run, batch_size in enumerate([2, 2, 1]):
        monkeypatch.setenv(teachers.CACHE_VARIABLE, str(tmp_path / str(run)))
        results.append(teachers.embed_image(GEMMA, pictures, batch_size=batch_size)[0])
    first, again, single = results
    assert np.array_equal(first, again)
    assert not np.array_equal(first[0], first[1])
    print(f"pictures batch 2 against 1: {np.abs(first - single).max():.2e}")
    np.testing.assert_allclose(first, single, rtol=0, atol=BATCH_TOLERANCE)


# --- against published numbers ---


@pytest.mark.parametrize("case", ["text_query", "text_document", "image"])
def test_gemma_matches_published_vectors(case):
    """Vectors of the official PyTorch model, published in meristax's own test data."""
    need(GEMMA)
    if not REFERENCE.exists():
        pytest.skip("reference file is not downloaded, see notes/teachers.md")
    from meristax.multimodal import EmbeddingGemma2Input, prepare_input

    assert hashlib.sha256(REFERENCE.read_bytes()).hexdigest() == REFERENCE_SHA256
    with np.load(REFERENCE, allow_pickle=False) as file:
        reference = {name: file[name] for name in file.files if case in name}

    # Our own preparation of the input that the reference script describes.
    _, tokenizer = teachers._load_gemma()
    down = np.broadcast_to(np.linspace(0, 255, 96, dtype=np.uint8)[:, None], (96, 144))
    across = np.broadcast_to(np.linspace(0, 255, 144, dtype=np.uint8)[None], (96, 144))
    both = ((down.astype(np.uint16) + across) // 2).astype(np.uint8)
    arguments = {
        "text_query": {
            "text": "task: search result | query: How does JAX handle automatic differentiation?"
        },
        "text_document": {
            "text": "title: JAX Overview | text: "
            "JAX transforms NumPy-like Python functions with grad, jit, and vmap."
        },
        "image": {
            "text": "<|image|> synthetic color gradient",
            "images": np.stack([down, across, both], axis=-1),
            "image_max_soft_tokens": 70,
        },
    }[case]
    ours = prepare_input(tokenizer=tokenizer, **arguments)
    assert np.array_equal(ours.input_ids, reference[f"input_{case}_ids"])
    if case == "image":
        # The budget is 70 tokens; a 96 x 144 picture uses 6 x 10 of them. 258880 is <|image|>.
        assert (ours.input_ids == 258880).sum() == 60
        assert np.array_equal(ours.pixel_values, reference["input_image_pixel_values"])
        assert np.array_equal(ours.image_position_ids, reference["input_image_image_position_ids"])

    vector = teachers._gemma([ours], batch_size=1)[0]
    expected = reference[f"f32_{case}"]
    print(f"{case}: largest difference {np.abs(vector - expected).max():.2e}, "
          f"cosine {vector @ expected:.8f}")
    np.testing.assert_allclose(vector, expected, rtol=0, atol=1e-5)


def test_minilm_matches_published_similarities(cache):
    """The 3 x 3 table printed in the README of sentence-transformers. Not full vectors."""
    need(MINILM)
    texts = ["The weather is lovely today.", "It's so sunny outside!", "He drove to the stadium."]
    vectors, _ = teachers.embed_text(MINILM, texts)
    published = [[1.0000, 0.6660, 0.1046], [0.6660, 1.0000, 0.1411], [0.1046, 0.1411, 1.0000]]
    print(np.round(vectors @ vectors.T, 5).tolist())
    np.testing.assert_allclose(vectors @ vectors.T, published, rtol=0, atol=6e-5)


def test_minilm_matches_official_onnx_export(cache):
    """The same weights in the model's own ONNX file, run by onnxruntime. Pooling is ours."""
    need(MINILM)
    onnxruntime = pytest.importorskip("onnxruntime")
    model = teachers._snapshot(MINILM) / "onnx" / "model.onnx"
    if not model.exists():
        pytest.skip("onnx/model.onnx is not downloaded")
    texts = [sentence for triple in TRIPLES for sentence in triple] + ["word " * 400]
    vectors, _ = teachers.embed_text(MINILM, texts)

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 2
    session = onnxruntime.InferenceSession(model, options, providers=["CPUExecutionProvider"])
    _, tokenizer = teachers._load_minilm()
    for text, vector in zip(texts, vectors, strict=True):
        ids = np.array([teachers._minilm_tokens(tokenizer, text)])
        feed = {"input_ids": ids, "attention_mask": ids * 0 + 1, "token_type_ids": ids * 0}
        mean = session.run(["last_hidden_state"], feed)[0][0].mean(axis=0)
        np.testing.assert_allclose(vector, mean / np.linalg.norm(mean), rtol=0, atol=1e-5)
    assert ids.shape == (1, teachers.MINILM_MAX_TOKENS)  # the long text was cut


def test_saved_record_is_readable(cache):
    need(MINILM)
    _, record = teachers.embed_text(MINILM, ["ball left"])
    with np.load(next(cache.glob("*.npz")), allow_pickle=False) as saved:
        assert json.loads(str(saved["record"])) == record
