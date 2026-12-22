# Teachers: what was checked and what was not

2026-12-22, CPU only. Code: `jepa_play/teachers.py`, tests: `tests/test_teachers.py`.

| | EmbeddingGemma 2 | MiniLM (the boring control) |
|---|---|---|
| Name in the code | `embeddinggemma-2` | `minilm` |
| Model | `google/embeddinggemma-2` at `f9972ac22e69` | `sentence-transformers/all-MiniLM-L6-v2` at `1110a243fdf4` |
| Port | meristax 3.0.0 | eqx-zoo 0.3.7 |
| Vector | 768 numbers, length 1 | 384 numbers, length 1 |
| Text prefix | `task: sentence similarity \| query: ` | none |
| Pictures | yes, no prefix, 280 picture tokens at most | no |
| Model licence | Apache-2.0 (the card also points to Google's prohibited use policy) | Apache-2.0 |
| Port licence | MIT, parts Apache-2.0 | Apache-2.0 |
| **Status** | text: matches published vectors. Pictures: **port not verified** in full, see below | **port not verified** by published vectors, but two other checks agree |

Every record says `verified: false`. That is a fixed value, not a measurement: a person decides when to change it.

## Compared with published numbers

| Check | Largest difference in one number |
|---|---|
| EmbeddingGemma 2, a query (17 tokens) | 8.4e-8 |
| EmbeddingGemma 2, a document with a title (27 tokens) | 1.2e-7 |
| EmbeddingGemma 2, a picture with a caption, 60 picture tokens (budget 70) | 2.4e-7 |
| MiniLM, the 3 x 3 similarity table in the sentence-transformers README | equal to the 4 printed decimals |
| MiniLM against its official ONNX file, 10 texts, one cut at 256 tokens | within 1e-5, about 1e-7 on the three that were printed |

- The EmbeddingGemma 2 vectors come from meristax's own test data: `tests/data/embeddinggemma2_reference.npz` at tag v3.0.0
  (commit `7b462d4f0aa0`). Its provenance file says they were made with the official PyTorch model (Transformers 5.24.1,
  float32) at the same model revision. The weight file here has the SHA-256 named there. The authors of the port published
  both the port and the reference; nobody independent did.
- MiniLM table: <https://github.com/huggingface/sentence-transformers/blob/main/README.md>. It is a table of similarities, not vectors.
- The ONNX file is in the model's own repository. onnxruntime ran it, the averaging and scaling in that check are ours.

## Not checked

- **Picture preparation.** The reference picture was cut into patches by meristax itself, so the match covers the network, not the
  resizing. The settings (bicubic, 0..255 to 0..1 to -1..1, RGB) were read and agree with the official config; the official
  resizing code was not run. **Way around it: draw teacher pictures at 768 x 768.** That size passes through without any
  resizing (tested, 256 tokens).
- A picture without a caption, and the budget of 280 picture tokens used here, against the official model. The reference has a
  caption and a budget of 70, of which its 96 x 144 picture uses 60 (6 x 10).
- The similarity prefix against the official model. The references use the search and document prefixes. The text of the prefix is
  the one in the model card and in the model's config.
- Any GPU run. `.venv-teacher` has the CPU build of JAX only.
- Audio and video. The audio weights are not loaded.

## Also seen

- Running twice gives identical vectors. Another batch size changes no number by more than 1e-7 (the test allows 2e-6).
- On three sentence triples the paraphrase is closer than the unrelated sentence, for both teachers. A smoke test, nothing more.
- **Pictures are slow on a CPU:** about one minute each at the default size, with two cores on a busy machine and compiling included.
  Text takes seconds. Peak memory of the whole test run was 3.9 GB.
- meristax would normally fetch its own converted weights from another repository. `teachers.py` reads Google's file directly, so
  the recorded revision is the true one. The list of tensor names is adapted from meristax (MIT, notice in the code).
- The cache does not know the batch size, because it does not matter beyond the tolerance. A change in our own code is not in the
  key either: after editing how inputs are prepared, empty the cache folder (`JEPA_TEACHER_CACHE`, default `.data/teacher/`).

## Set it up again

    uv venv --python 3.12 .venv-teacher
    uv pip install --python .venv-teacher/bin/python "meristax[multimodal]==3.0.0" eqx-zoo==0.3.7 \
        jax==0.12.2 equinox==0.13.8 numpy==2.5.5 pillow==13.0.0 tokenizers==1.0.0 \
        huggingface-hub==2.8.0 safetensors==0.8.0 onnxruntime==1.32.0 pytest==9.2.0
    # weights, 1.6 GB:
    .venv-teacher/bin/python -c "from jepa_play.teachers import _snapshot as s; [s(n, download=True) for n in ('embeddinggemma-2', 'minilm')]"
    JAX_PLATFORMS=cpu .venv-teacher/bin/python -m pytest -rs tests/test_teachers.py

No PyTorch gets installed. onnxruntime is only for the one MiniLM check. The published-vector and ONNX tests skip unless these files are fetched by hand:
the reference `.npz` above into `.data/teacher/reference/`, and `onnx/model.onnx` of MiniLM into the Hugging Face cache.
