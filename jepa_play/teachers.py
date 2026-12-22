"""Frozen teachers: captions and pictures in, unit-length vectors out. No PyTorch.

    vectors, record = embed_text("embeddinggemma-2", ["star left", "star right"])
    vectors, record = embed_image("embeddinggemma-2", [picture])

A cached answer needs only numpy and Pillow. Computing a new one needs `.venv-teacher` and
the downloaded weights: see notes/teachers.md, which also says what was checked.
"""
import functools
import hashlib
import importlib.metadata
import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

CACHE_VARIABLE = "JEPA_TEACHER_CACHE"
DEFAULT_CACHE = Path(__file__).resolve().parents[1] / ".data" / "teacher"

TEACHERS = {
    "embeddinggemma-2": {
        "model": "google/embeddinggemma-2",
        "revision": "f9972ac22e696a105c482202646979e33e4b5a1e",
        "port": "meristax",
        "port_version": "3.0.0",
        "text_prefix": "task: sentence similarity | query: ",
        "dimension": 768,
        "files": ["model.safetensors", "tokenizer.json"],
    },
    "minilm": {
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "port": "eqx-zoo",
        "port_version": "0.3.7",
        "text_prefix": "",
        "dimension": 384,
        "files": ["model.safetensors", "tokenizer.json", "config.json", "modules.json",
                  "1_Pooling/config.json", "sentence_bert_config.json"],
    },
}

IMAGE_SOFT_TOKENS = 280  # the model card's default; every picture is resized to fill it
MINILM_MAX_TOKENS = 256  # from the model's sentence_bert_config.json, [CLS] and [SEP] included


def embed_text(name, texts, batch_size=8):
    """Return float32 vectors (one row per text) and the record of how they were made."""
    texts = _as_list(texts, "texts")
    if not all(isinstance(text, str) for text in texts):
        raise TypeError("texts must be strings")
    record = make_record(name, "text")
    compute = {"embeddinggemma-2": _gemma_text, "minilm": _minilm_text}[name]
    prefixed = [record["prefix"] + text for text in texts]
    return _cached(record, [t.encode() for t in texts], lambda: compute(prefixed, batch_size))


def embed_image(name, pictures, batch_size=2):
    """Like embed_text, for PIL pictures or uint8 arrays shaped (H, W) or (H, W, 3)."""
    record = make_record(name, "image")
    pictures = [_as_rgb(picture) for picture in _as_list(pictures, "pictures")]
    content = [repr(p.shape).encode() + p.tobytes() for p in pictures]
    return _cached(record, content, lambda: _gemma_image(pictures, batch_size))


def make_record(name, kind):
    """Everything that decides the vectors, apart from the input itself."""
    if name not in TEACHERS:
        raise ValueError(f"unknown teacher {name!r}, expected one of {sorted(TEACHERS)}")
    if kind == "image" and name != "embeddinggemma-2":
        raise ValueError(f"{name} reads text only")
    teacher = TEACHERS[name]
    record = {
        "kind": kind,
        "model": teacher["model"],
        "revision": teacher["revision"],
        "port": teacher["port"],
        "port_version": teacher["port_version"],
        "precision": "float32, matmul highest",
        "prefix": teacher["text_prefix"] if kind == "text" else "",
        "dimension": teacher["dimension"],
        "verified": False,
    }
    if kind == "image":
        record["image_soft_tokens"] = IMAGE_SOFT_TOKENS
    return record


# --- inputs and cache ---


def _as_list(items, what):
    if isinstance(items, (str, bytes, Image.Image)):
        raise TypeError(f"{what} must be a list, not a single item")
    items = list(items)
    if not items:
        raise ValueError(f"{what} is empty")
    return items


def _as_rgb(picture):
    if isinstance(picture, Image.Image):
        return np.asarray(picture.convert("RGB"))
    picture = np.asarray(picture)
    # A float picture could mean 0..1 or -1..1 or 0..255. Refuse instead of guessing.
    if picture.dtype != np.uint8:
        raise TypeError(f"pictures must be uint8 (0..255), got {picture.dtype}")
    if picture.ndim == 2:
        picture = np.repeat(picture[:, :, None], 3, axis=2)
    if picture.ndim != 3 or picture.shape[2] != 3:
        raise ValueError(f"expected (H, W) or (H, W, 3), got {picture.shape}")
    return picture


def cache_key(record, content):
    digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode())
    for item in content:
        digest.update(hashlib.sha256(item).digest())  # hashed one by one: ["ab"] is not ["a", "b"]
    return digest.hexdigest()


def _cached(record, content, compute):
    folder = Path(os.environ.get(CACHE_VARIABLE) or DEFAULT_CACHE)
    path = folder / f"{cache_key(record, content)}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            return saved["vectors"], json.loads(str(saved["record"]))

    vectors = np.asarray(compute(), dtype=np.float32)
    if vectors.shape != (len(content), record["dimension"]):
        raise RuntimeError(f"the teacher returned shape {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise RuntimeError("the teacher returned NaN or infinity")

    # Write beside the target, then rename: a killed run leaves no half file under the real name.
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False) as file:
        np.savez(file, vectors=vectors, record=json.dumps(record))
    os.replace(file.name, path)
    return vectors, record


# --- models ---


def _snapshot(name, download=False):
    """Folder with the pinned files. Checks the port version. Downloads only when asked."""
    from huggingface_hub import snapshot_download

    teacher = TEACHERS[name]
    installed = importlib.metadata.version(teacher["port"])
    if installed != teacher["port_version"]:
        raise RuntimeError(f"{teacher['port']} is {installed}, expected {teacher['port_version']}")
    return Path(
        snapshot_download(
            teacher["model"],
            revision=teacher["revision"],
            allow_patterns=teacher["files"],
            local_files_only=not download,
        )
    )


def _run_in_batches(apply, batches):
    """Compile `apply(one example)`, run it over padded batches, stack the rows."""
    import equinox as eqx
    import jax

    # Without "highest", a GPU may silently use a reduced precision for float32 products.
    with jax.default_matmul_precision("highest"):
        run = eqx.filter_jit(jax.vmap(apply))
        return np.concatenate([np.asarray(run(batch)) for batch in batches])


def _slices(items, size):
    return [items[start : start + size] for start in range(0, len(items), size)]


@functools.lru_cache(maxsize=1)
def _load_minilm():
    from eqx_zoo import Encoder
    from tokenizers import Tokenizer

    folder = _snapshot("minilm")
    return Encoder.from_pretrained(folder), Tokenizer.from_file(str(folder / "tokenizer.json"))


def _minilm_tokens(tokenizer, text):
    # The tokenizer file asks for padding and truncation of its own. Switch both off, then cut
    # the way sentence-transformers does: keep the final [SEP].
    ids = tokenizer.compile().encode(text, padding=None, truncation=None).ids
    return ids if len(ids) <= MINILM_MAX_TOKENS else ids[: MINILM_MAX_TOKENS - 1] + ids[-1:]


def _minilm_text(texts, batch_size):
    model, tokenizer = _load_minilm()
    rows = [_minilm_tokens(tokenizer, text) for text in texts]

    def batch(rows):
        length = -(-max(map(len, rows)) // 32) * 32  # round up, so few lengths get compiled
        ids = np.zeros((len(rows), length), np.int32)
        mask = np.zeros((len(rows), length), bool)
        for i, row in enumerate(rows):
            ids[i, : len(row)] = row
            mask[i, : len(row)] = True
        return ids, mask

    return _run_in_batches(lambda x: model.embed(*x), map(batch, _slices(rows, batch_size)))


# Checkpoint name -> meristax name, applied in this order.
# Adapted from models/embeddinggemma2.py in meristax 3.0.0:
# MIT License, Copyright (c) 2024 Clément POIRET, 2024-2026 Meristax contributors.
# The permission notice is the same MIT text as in ./LICENSE.
_GEMMA_NAMES = [
    (r"^language_model\.ple\.per_layer_model_projection\.", "text_model.ple.proj."),
    (r"^language_model\.ple\.per_layer_projection_norm\.", "text_model.ple.norm."),
    (r"^language_model\.embed_tokens\.", "text_model.token_embedding."),
    (r"^language_model\.layers\.", "text_model.blocks."),
    (r"^language_model\.", "text_model."),
    (r"^vision_tower\.patch_embedder\.input_proj\.", "vision_tower.patch_embed."),
    (r"^vision_tower\.patch_embedder\.position_embedding_table$", "vision_tower.pos_embed"),
    (r"^vision_tower\.encoder\.layers\.", "vision_tower.blocks."),
    (r"^embed_vision\.embedding_projection\.", "vision_tower.projector.proj."),
    (r"\.linear\.weight$", ".weight"),
    (r"\.input_layernorm\.", ".norm1."),
    (r"\.post_attention_layernorm\.", ".post_attn_norm."),
    (r"\.pre_feedforward_layernorm\.", ".norm2."),
    (r"\.post_feedforward_layernorm\.", ".post_mlp_norm."),
    (r"\.self_attn\.o_proj\.", ".attn.proj."),
    (r"\.self_attn\.([qkv])_proj\.", r".attn.\1."),
    (r"\.self_attn\.", ".attn."),
    (r"\.mlp\.(gate|up|down)_proj\.", r".mlp.\1."),
    (r"\.ple_block\.per_layer_input_gate\.", ".ple_block.input_gate."),
    (r"\.ple_block\.per_layer_projection\.", ".ple_block.projection."),
    (r"\.ple_block\.post_per_layer_input_norm\.", ".ple_block.post_norm."),
]


def _meristax_name(name):
    for pattern, replacement in _GEMMA_NAMES:
        name = re.sub(pattern, replacement, name)
    return name


@functools.lru_cache(maxsize=1)
def _load_gemma():
    """Google's own weight file in the port's modules: text and vision, no audio.

    meristax would download its converted copy from another repository. Reading the official
    file keeps the recorded revision true. Every tensor must fit exactly one place.
    """
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from meristax.multimodal import EmbeddingGemma2Tokenizer
    from meristax.multimodal.models import embeddinggemma2
    from safetensors import safe_open

    folder = _snapshot("embeddinggemma-2")
    empty = eqx.filter_eval_shape(embeddinggemma2, modalities=("text", "vision"))

    with safe_open(folder / "model.safetensors", framework="flax") as file:
        source = {
            _meristax_name(name): name
            for name in file.keys()
            if not name.startswith(("audio_tower.", "embed_audio."))
        }

        def fill(path, leaf):
            if not isinstance(leaf, jax.ShapeDtypeStruct):
                return leaf
            name = jax.tree_util.keystr(path, simple=True, separator=".")
            tensor = file.get_tensor(source.pop(name))
            if tensor.shape != leaf.shape:
                raise ValueError(f"{name}: file has {tensor.shape}, port expects {leaf.shape}")
            return tensor.astype(jnp.float32)

        model = jax.tree_util.tree_map_with_path(fill, empty)
    if source:
        raise ValueError(f"{len(source)} tensors were not used, for example {min(source)}")
    return model, EmbeddingGemma2Tokenizer(path=folder / "tokenizer.json")


def _gemma(inputs, batch_size):
    from meristax.multimodal import collate_inputs

    model, _ = _load_gemma()
    batches = map(collate_inputs, _slices(inputs, batch_size))
    return _run_in_batches(lambda x: model(x, inference=True), batches)


def _gemma_text(texts, batch_size):
    from meristax.multimodal import prepare_input

    _, tokenizer = _load_gemma()
    return _gemma([prepare_input(text=t, tokenizer=tokenizer) for t in texts], batch_size)


def _gemma_image(pictures, batch_size):
    from meristax.multimodal import prepare_input

    _, tokenizer = _load_gemma()
    inputs = [
        prepare_input(images=p, tokenizer=tokenizer, image_max_soft_tokens=IMAGE_SOFT_TOKENS)
        for p in pictures
    ]
    return _gemma(inputs, batch_size)
