# The teacher on the GPU

2026-12-22, RTX 3090 (24 GB), driver 580.196.07, EmbeddingGemma 2 through `jepa_play/teachers.py`, float32,
`jax_default_matmul_precision=highest`. **All of idea 07 fits in about ten minutes, so no smaller version is needed.**

This note is about speed and equal numbers. It says nothing about what the teacher knows.

## How to run it

    XLA_FLAGS=--xla_gpu_enable_triton_gemm=false \
    JAX_COMPILATION_CACHE_DIR=.data/jax-cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 \
    XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.46 PYTHONPATH=. \
    .venv-teacher-gpu/bin/python your_script.py

- **The first flag matters.** With XLA's default kernels, compiling one caption shape took 126 s (161 s in a second try).
  Without the Triton matrix kernels it took 33 s, on the same busy machine. Running was not slower in that small test.
- The compile cache brings a repeated shape down to 2-6 s, also in a new process.
- The memory fraction is a hard stop at 11 GB for JAX's own memory.
- Use `batch_size=4` for pictures and 8 for captions. Those are the batch sizes compared with the CPU below.

## GPU against CPU

Ten captions and four 768 x 768 cards of the star (left, right, top, bottom, seed 0). CPU: `.venv-teacher`, pictures one at a time.

| GPU run | Captions: largest difference in one number | Pictures: largest difference | Lowest cosine, all vectors |
|---|---|---|---|
| default flags, pictures one at a time | 1.2e-7 | 1.8e-7 | 1 - 9.3e-13 |
| fast flag, pictures one at a time | 1.2e-7 | 2.1e-7 | 1 - 1.1e-12 |
| fast flag, pictures in fours | 1.2e-7 | 4.5e-7 | 1 - 4.9e-12 |

Captions ran in batches of 8 every time. Pictures in batches of 8 were timed but not compared with the CPU.
`tests/test_teachers.py` also passes in the GPU environment with the fast flag (21 passed, none skipped), including the published vectors.

## Speed and memory

Fast flag, inputs already drawn. "Run" excludes compiling. "First call" is compiling plus one batch, without the compile cache.

| Input | Batch | Run | Preparing on the CPU | First call | Peak VRAM (JAX) |
|---|---|---|---|---|---|
| 768 picture | 1 | 0.098 s each | 0.004 s each | 22 s | 1.9 GiB |
| 768 picture | 4 | 0.086 s each | 0.004 s each | 67 s | 2.4 GiB |
| 768 picture | 8 | 0.082 s each | 0.002 s each | 25 s | 3.1 GiB |
| captions | 1 | 0.57 s per 100 | 0.02 s per 100 | 33 s | 1.8 GiB |
| captions | 4 | 0.25 s per 100 | under 0.01 s per 100 | 47 s | 1.8 GiB |
| captions | 8 | 0.18 s per 100 | under 0.01 s per 100 | 21 s | 1.8 GiB |

- Peak VRAM is what JAX handed out. `nvidia-smi`, sampled every two seconds, showed at most 4.3 GiB for the whole process, at batch 4
  or smaller. Batch 8 was not sampled that way.
- First-call times depend on how busy the CPU is (load was 20 to 150), so they do not rank the batch sizes.

## The whole of idea 07

80 recipes x 4 jitter x 5 seeds x 2 picture sizes = 3200 pictures. The captions are the same for every seed: 240 in all.

One seed was really run through `embed_image` and `embed_text`, with a warm compile cache:

| Step | Time |
|---|---|
| draw 320 scenes at 32 and 768, enlarge the 32 ones to 768 | 1.8 s |
| load the model | 7 s |
| 240 captions | 2 s |
| 320 pictures drawn at 768 | 35 s |
| 320 pictures drawn at 32, enlarged to 768 | 35 s |
| **one seed, total** | **81 s** |

Five seeds: about 5 x 72 s + 9 s = **a bit over 6 minutes**, plus 1 to 2 minutes of compiling the first time. Call it ten.
This is an estimate from one seed. It covers the vectors only, not the probes, and not waiting for the GPU.

**Embed one seed at a time.** `embed_image` prepares all its pictures before the first batch; one seed peaked at 3.5 GiB of ordinary
memory. All 1600 pictures of a size in one call would need roughly 11 GiB for the prepared pictures alone (computed, not run).

## Set it up again

The packages of `.venv-teacher` (see `notes/teachers.md`) plus the CUDA 13 build of the same JAX. No PyTorch, 4.3 GB on disk.

    uv venv --python 3.12 .venv-teacher-gpu
    uv pip freeze --python .venv-teacher/bin/python > /tmp/teacher.txt
    uv pip install --python .venv-teacher-gpu/bin/python -r /tmp/teacher.txt "jax[cuda13]==0.12.2"

The NVIDIA packages here were pinned to the versions of `.venv-cuda13`, for example `nvidia-cuda-runtime` 13.5.76,
`nvidia-cublas` 13.11.0.59 and `nvidia-cudnn-cu13` 9.29.0.40. The commands above may pick newer ones.
