# JAX Tooling Scout (2026-12-21)

Scope: JAX tooling for ViT JEPA training (5–90M params) on 1x RTX 3090 (24 GB, Ampere `sm_86`), baseline `jax 0.12.2`, `equinox 0.13.8`, `optax 0.2.9`, `grain 0.2.19`, `sugolov/jepax` (last commit `2026-05-05`).
Verification method: `search_web` summaries only; URLs were not opened directly and no code was executed. Entries where commit dates, `LICENSE` files, `tests/` contents, or paper body tables were not verified directly are marked `not opened`.

---

## Top 10 Findings

1. **`jax 0.12.2` targets CUDA 12 wheel cutoff (`jax-ml/jax` Discussion `#31964`, `2026-12-15` target)**
   - Links: https://github.com/jax-ml/jax/discussions/31964 | https://docs.jax.dev/en/latest/installation.html
   - Version / Date: `jax 0.12.2` (scheduled `2026-12-15`; `0.12.1` on `2026-11-18`; `0.12.0` on `2026-10-19`).
   - Finding: RFC `#31964` targeted `jax 0.12.2` as the cutoff for publishing CUDA 12 wheels. CUDA 13 wheels require CUDA `>= 13.0`, cuDNN `>= 9.12` and `< 10.0`, NCCL `>= 2.18`, and a CUDA 13 NVIDIA driver. Ampere (`sm_86`) stays supported under CUDA 13 (Maxwell, Pascal, Volta dropped). Discussion thread: not opened.

2. **`huggingface/transformers` `5.0.0` removed Flax/JAX (`2026-01-26`)**
   - Link: https://github.com/huggingface/transformers/releases
   - Version / Date: `transformers 5.0.0` (`2026-01-26`).
   - Finding: `FlaxAutoModel` and all Flax and TensorFlow backends were removed with no fallback. Text encoders and language decoders in JAX load weights through `google-deepmind/gemma`, `google-research/big_vision`, `RhizomeResearch/meristax`, `xquantize/eqx-zoo`, `jax-ml/bonsai`, `erfanzar/EasyDeL`, or `google/tunix` (or pin `transformers<5`). Release page: not opened.

3. **`dhidary/le-wm-jax` ports LeWorldModel (ViT + SIGReg + CEM) to JAX + Equinox (`2026`)**
   - Links: https://github.com/dhidary/le-wm-jax | https://huggingface.co/DavidHidary/lewm-jax | https://arxiv.org/abs/2603.19312
   - Version / Date: paper `arXiv:2603.19312` (`2026-03`, NeurIPS 2026); commit date: not opened; unversioned.
   - Finding: Ports `lucas-maes/le-wm` to JAX + Equinox with SIGReg anti-collapse loss, CEM latent planner, Safetensors weights (PushT, Cube, TwoRooms, Reacher), MIT licence, and parity tests against PyTorch checkpoints on CPU and TPU. Repo files: not opened.

4. **SIGReg in JAX exists in three repos (`ecntu/min-lejepa`, `dhidary/le-wm-jax`, `mdda/biological-sigreg`); no PyPI package found**
   - Links: https://github.com/ecntu/min-lejepa | https://github.com/dhidary/le-wm-jax | https://github.com/mdda/biological-sigreg
   - Version / Date: `LeJEPA` paper `arXiv:2511.08544` (`2025-11`); NeurReps 2026 abstract (`2026`); commit dates: not opened; unversioned.
   - Finding: `ecntu/min-lejepa` implements LeJEPA + SIGReg in JAX on `mnist1d` matching `galilai-group/lejepa` pooling; `dhidary/le-wm-jax` implements SIGReg in Equinox; `mdda/biological-sigreg` (MIT) verifies SIGReg gradients with seven `jax.grad` checks in `verify_gradients.py`. Source files: not opened.

5. **`jax-ml/bonsai` includes `bonsai/models/vjepa2` in JAX/Flax (`Apache-2.0`)**
   - Link: https://github.com/jax-ml/bonsai
   - Version / Date: `2026`; unversioned; commit date for `vjepa2`: not opened.
   - Finding: Implements V-JEPA 2 in JAX/Flax with `jax.jit` aligned to Hugging Face `vjepa2` weights, alongside Qwen 3 (ready) and Gemma 3 (in progress). Presence of training loops or V-JEPA 2-AC predictor: not opened.

6. **Ampere (`sm_86`) defaults `float32` matmul to TF32; `eqx.nn.MultiheadAttention` does not auto-dispatch to cuDNN FlashAttention**
   - Links: https://docs.jax.dev/en/latest/jax.lax.html | https://github.com/patrick-kidger/equinox/issues/732 | https://github.com/jax-ml/jax/issues/42929 | https://github.com/jax-ml/jax/issues/29605
   - Version / Date: `jax 0.12.x` (`2026`), `equinox 0.13.8` (`2026-05-05`).
   - Finding: `jax_default_matmul_precision` defaults to `"default"` (TF32 on Ampere for `float32` inputs; use `"highest"` or `DotAlgorithmPreset.F32_F32_F32` for IEEE `float32`). Equinox attention requires calling `jax.nn.dot_product_attention(..., implementation="cudnn")` for O(N) memory, subject to `#29605` (`jax.vmap` incompatibility) and `#42929` (all-masked `-inf` row returns `0.0` in cuDNN vs `NaN` in XLA). Issue pages: not opened.

7. **Orbax `0.12.13` (`2026-11-30`) requires `eqx.partition` for Equinox models; `v1` API and atomicity modes shipped in `2026`**
   - Links: https://github.com/google/orbax/releases | https://pypi.org/project/orbax-checkpoint/
   - Version / Date: `orbax-checkpoint 0.12.13` (`2026-11-30`; `0.12.12` on `2026-11-19`).
   - Finding: Passing `eqx.Module` to `PyTreeSave` fails on non-array leaves (`custom_jvp`, callables). Split via `eqx.partition(model, eqx.is_array_like)`, save/restore arrays with `PyTreeSave`/`PyTreeRestore`, then `eqx.combine`. 2026 changes: `orbax.checkpoint.v1`, `AtomicityOptions`/`commit_success.txt`, `PositionalSharding` removed, protobuf `>= 6.33.5`. Release notes: not opened.

8. **Equinox model zoos for vision/text distillation and decoders: `RhizomeResearch/meristax 3.0.0+` (`2026-12`) and `xquantize/eqx-zoo`**
   - Links: https://github.com/RhizomeResearch/meristax | https://pypi.org/project/meristax/ | https://github.com/xquantize/eqx-zoo
   - Version / Date: `meristax 3.0.0+` (`2026-12`, renamed from `equimo 2.8.2`); `eqx-zoo` date/version: not opened.
   - Finding: `meristax` provides JAX + Equinox vision backbones (ViT, DINOv2, ConvNeXt V2, TIPS, SigLIP 2 ports), language encoders/tokenizers (SentencePiece, CLIP BPE), and LoRA/DoRA. `eqx-zoo` provides JAX + Equinox ports of Llama, Qwen2, Qwen3, and Gemma verified numerically against PyTorch forward and backward passes. Repo files: not opened.

9. **Apache-2.0 embedders and sub-2B decoders fitting 24 GB VRAM: SigLIP 2, EmbeddingGemma 2 (`2026-10-06`), Qwen3 (`0.6B`/`1.7B`), Gemma 4 E2B (`2026-04-02`)**
   - Links: https://arxiv.org/abs/2502.14786 | https://huggingface.co/google/embeddinggemma-2 | https://huggingface.co/Qwen/Qwen3-Embedding-0.6B | https://huggingface.co/collections/google/gemma-4
   - Version / Date: SigLIP 2 (`2025-02-20`), Qwen3-Embedding-0.6B (`2025-06`), Gemma 4 (`2026-04-02`, `gemma 4.0.1`), EmbeddingGemma 2 (`2026-10-06`, 740M total / 270M text-only module), `easydel 0.3.0` (`2026-07-27`).
   - Finding: SigLIP 2 runs in JAX/Flax (`big_vision`) and Equinox (`meristax`); Qwen3-0.6B/1.7B runs in Equinox (`eqx-zoo`) and Flax (`bonsai`, `EasyDeL`); Gemma 4 and Gemma 3 (270M/1B) run in JAX/Flax (`gemma 4.0.1`, `EasyDeL`, `google-tunix`). EmbeddingGemma 2 JAX loader script: not opened.

10. **No `2026` JAX (`0.10–0.12`) vs PyTorch (`torch.compile`) benchmark with code was found for ViT-Ti/S/B (5–90M) on RTX 3090/4090/5090**
    - Links: https://github.com/hengyuan-hu/jax-vs-pytorch | https://github.com/phlippe/uvadlc_notebooks_benchmarking | https://arxiv.org/abs/2507.03312 | https://github.com/jax-ml/jax/issues/24934
    - Version / Date: `arXiv:2507.03312` (`2025-07`); benchmark dates/JAX versions in other repos: not opened.
    - Finding: Measurements with code are pre-2025 (`uvadlc` RTX 3090 CIFAR-10 ViT: `27m 10s` JAX vs `28m 40s` eager PyTorch), missing JAX fp16/bf16 (`hengyuan-hu/jax-vs-pytorch` RTX 4090 `float32`: `797` JAX vs `736` `torch.compile` vs `672` eager), JAX-only (`MPX` RTX 4070 CIFAR-100 ViT: `1.7x` time / `1.8x` VRAM vs `float32`), or A100/H100 (`keras.io`, `jax#24934`). Blog claims of "within 10%" have no code (illustrative only).

---

## 1. JAX JEPA / LeJEPA / V-JEPA / EB-JEPA Implementations & SIGReg

### Baseline
- **`sugolov/jepax`**
  - Link: https://github.com/sugolov/jepax
  - Date / Version: last commit `2026-05-05` (baseline); `v0`.
  - Stack & reproduction: JAX + Equinox; I-JEPA (PyTorch config/loss parity, 8x A100 data-parallel setup). LeJEPA, V-JEPA, EB-JEPA, RCDM, and MPX benchmarks are roadmap entries only.
  - Licence: Apache-2.0.
  - Tests: `tests/` directory, `.flake8`, `.pre-commit-config.yaml` (contents not opened).

### JAX Repositories (`2025–2026`)
- **`dhidary/le-wm-jax`** (LeWorldModel port)
  - Links: https://github.com/dhidary/le-wm-jax | https://huggingface.co/DavidHidary/lewm-jax | https://arxiv.org/abs/2603.19312
  - Date / Version: paper `arXiv:2603.19312` (`2026-03`, NeurIPS 2026); last commit date: not opened; unversioned.
  - Stack & reproduction: JAX + Equinox; ViT encoder, latent predictor, SIGReg loss, CEM latent planner, PyTorch/Safetensors weight conversion (PushT, Cube, TwoRooms, Reacher).
  - Licence: MIT.
  - Tests: parity validation scripts against PyTorch checkpoints on HDF5 data across CPU and TPU v4/v5e/v6e (test files not opened).

- **`jax-ml/bonsai` (`bonsai/models/vjepa2`)**
  - Link: https://github.com/jax-ml/bonsai
  - Date / Version: `2026`; unversioned; last commit date for `bonsai/models/vjepa2`: not opened.
  - Stack & reproduction: JAX + Flax (`jax.jit`); V-JEPA 2 aligned with Hugging Face `vjepa2`. Training scripts or V-JEPA 2-AC predictor support: not opened.
  - Licence: Apache-2.0.
  - Tests: not opened.

- **`ecntu/min-lejepa`**
  - Link: https://github.com/ecntu/min-lejepa
  - Date / Version: follows `arXiv:2511.08544` (`2025-11`); last commit date: not opened; unversioned.
  - Stack & reproduction: JAX; LeJEPA + SIGReg on `mnist1d`, matching SIGReg pooling in `galilai-group/lejepa` experiment code rather than `MINIMAL.md`.
  - Licence: not opened.
  - Tests: not opened.

- **`mdda/biological-sigreg`**
  - Link: https://github.com/mdda/biological-sigreg
  - Date / Version: NeurReps 2026 extended abstract (`2026`); last commit date: not opened; unversioned.
  - Stack & reproduction: JAX (`jax.grad`, `jax.vmap`, `jax.random`); training uses local synaptic rules (no backprop), with `biological_model.py` and `verify_gradients.py` checking SIGReg gradient identities.
  - Licence: MIT.
  - Tests: `verify_gradients.py` runs 7 `jax.grad` identity checks and exits non-zero on mismatch (file not opened).

- **`SauravMaheshkar/jepa-jax`**
  - Link: https://github.com/SauravMaheshkar/jepa-jax
  - Date / Version: last commit date: not opened (not confirmed after `2026-05-05`); unversioned.
  - Stack & reproduction: JAX JEPA implementations (`configs/`, GitHub Actions CI; architectures not opened).
  - Licence: MIT.
  - Tests: `tests/` directory with CI workflow (contents not opened).

### Hybrid / PyTorch-Only Reference Repositories (No JAX Port Found Beyond Above)
- **`AIGeeksGroup/JEPA4R`** — https://github.com/AIGeeksGroup/JEPA4R | https://arxiv.org/abs/2611.19771 (`2026-11`, Apache-2.0): 4D point-cloud JEPA world model with SIGReg. World-model training uses PyTorch 2.8+; JAX/Flax is isolated to sub-interpreter downstream policy/evaluation modules (DQC on latents). Repo files: not opened.
- **`galilai-group/lejepa`** — https://github.com/galilai-group/lejepa | https://arxiv.org/abs/2511.08544 (`2025-11`): PyTorch only.
- **`galilai-group/tabular-sigreg`** — https://github.com/galilai-group/tabular-sigreg (`2026`, `experiments/` runner scripts; licence file not opened): PyTorch (`stable-pretraining`, CUDA, HDF5).
- **`facebookresearch/eb_jepa`** — https://github.com/facebookresearch/eb_jepa | https://arxiv.org/abs/2602.03604 (`2026-02-03`, v3 `2026-04-08`, Apache-2.0): PyTorch only.
- **`facebookresearch/vjepa2`** — https://github.com/facebookresearch/vjepa2 (`2025–2026`, MIT + Apache-2.0 utilities): PyTorch only (V-JEPA 2, V-JEPA 2-AC, V-JEPA 2.1).
- **`MLO-lab/LeVJEPA`** — https://github.com/MLO-lab/LeVJEPA | https://arxiv.org/abs/2608.27395 (`2026-08-27`, MIT): PyTorch only (video pretraining with SIGReg, no EMA or stop-grad).

### SIGReg in JAX Summary
- Implemented in JAX inside `ecntu/min-lejepa` (`mnist1d`), `dhidary/le-wm-jax` (Equinox LeWorldModel), and `mdda/biological-sigreg` (`verify_gradients.py`).
- No PyPI JAX SIGReg package and no `galilai-group` JAX port were found as of `2026-12-21`.

---

## 2. Single-GPU JAX Training Utilities (Versions & Changes Since `2026-06-21`)

### Core Runtime Reference
- **`jax` / `jaxlib`** — https://github.com/jax-ml/jax/releases | https://docs.jax.dev/en/latest/changelog.html
  - Version / Date: `0.12.2` (scheduled `2026-12-15`; `0.12.1` on `2026-11-18`; `0.12.0` on `2026-10-19`; `0.12.0.1` on `2026-10-22`).
  - Changes (`0.10`–`0.12.2`, mid–late `2026`):
    - `0.10`: Bazel Bzlmod build migration; free-threaded Python (`3.13t`–`3.15t`) thread-safety fixes; `irfftn`/`irfft2` GPU C2R lowering (~1.4x speedup); `Mesh` allocation reductions.
    - `0.11`: `EffortLevel` enum replaces `exec_time_optimization_effort` and `memory_fitting_effort`; x86-64 prebuilt wheels require Intel Haswell (AVX2 + FMA); export backwards-compatibility enforcement.
    - `0.12`: `jax.pallas` namespace (`jax.pallas.mosaic_gpu`, `jax.pallas.fuser`); `jax.grad(..., with_logs=...)` and `jax.value_and_grad(..., with_logs=...)`; `jax.avals` shorthands; `jax.lax.fma` / `jax.lax.fmuladd`; `DotAlgorithmPreset` float8 and `bfloat16` emulation presets; `0.12.2` targeted as CUDA 12 wheel cutoff.
    - `CHANGELOG.md`: not opened.
- **`equinox`** — https://github.com/patrick-kidger/equinox/releases
  - Version / Date: `0.13.8` (`2026-05-05`; `0.13.7` on `2026-04-20`).
  - Changes in last 6 months: no release after `0.13.8` (`0.13.9` not tagged). `0.13.8` added `uv`/dependency-group updates, `BoundMethod` typing, and progress meters. Commits after `2026-05-05`: not opened.

### Mixed Precision
- **`mixed-precision-for-JAX` (`mpx`)** — https://github.com/Data-Science-in-Mechanical-Engineering/mixed_precision_for_JAX | https://pypi.org/project/mixed-precision-for-JAX/ | https://arxiv.org/abs/2507.03312
  - Version / Date: `0.1.8` (`2025-07-14`; `0.1.7` on `2025-07-13`; paper `2025-07`).
  - API: PyTree support for Equinox and Flax (`mpx.filter_grad`, `mpx.optimizer_update`, `mpx.force_full_precision` for softmax/reductions), dynamic `float16` loss scaling, `float32` master weights/optimizer states.
  - Changes in last 6 months: no PyPI release since `2025-07-14` (GitHub commits not opened).
- **`jmp`** — https://github.com/google-deepmind/jmp | https://pypi.org/project/jmp/
  - Version / Date: `0.0.4` (`2023-01-30`).
  - API / constraint: `jmp.Policy` (`params`/`compute`/`output` dtypes); fails on Equinox PyTrees containing non-array leaves.
  - Changes in last 6 months: none (no release since `2023-01-30`).
- **Ampere note**: RTX 3090 (`sm_86`) executes `bfloat16` on Tensor Cores without loss scaling; `float32` master weights + `bfloat16` matmuls/activations + `float32` reductions (LayerNorm, softmax, SIGReg Epps–Pulley test) avoids `float16` underflow.

### Gradient Checkpointing
- **`jax.checkpoint` / `jax.checkpoint_policies`** — https://docs.jax.dev/en/latest/gradient-checkpointing.html
  - Version / Date: `jax 0.12.2` (`2026-12`).
  - Changes in last 6 months (`0.10`–`0.12`): `jax.checkpoint_policies` converted from namespace object to submodule (`from jax.checkpoint_policies import checkpoint_dots`); narrowed static type annotations on `jax.checkpoint`, `jax.custom_vjp`, `jax.shard_map` (flags aliased `Ref` misuse). `dots_with_no_batch_dims_saveable` matches `jax.lax.dot_general` only (NVIDIA TransformerEngine GEMMs require TE's own policy).
- **`eqx.filter_checkpoint`** — https://docs.kidger.site/equinox/api/transformations/
  - Version / Date: `equinox 0.13.8` (`2026-05-05`).
  - Usage: wraps `jax.checkpoint` while filtering static leaves on `eqx.Module` methods; accepts `policy=jax.checkpoint_policies.*`. Changes in last 6 months: none.

### Optax Schedules & EMA Helpers
- **`optax`** — https://github.com/google-deepmind/optax/releases | https://pypi.org/project/optax/
  - Version / Date: `0.2.9` (`2026-11-11`; `0.2.8` on `2026-03-20`).
  - Primitives: `optax.warmup_cosine_decay_schedule`, `optax.join_schedules`, `optax.ema`, `optax.incremental_update`, `optax.MultiStep`, `optax.contrib.muon`.
  - Changes in last 6 months (`0.2.9`, `2026-11-11`): microbatching size-0 batch support (`#1638`, `#1655`); `Muon` Newton-Schulz unroll memory reduction (presets landed in `0.2.8` `#1602`); `pytype`/`jax.typing.ArrayLike` fixes (`#1648`); `sigmoid_binary_cross_entropy` annotations (`#1653`); `optax._src.utils.safe_norm` removed; TensorFlow removed from examples (`#1610`); GPU complex LARS test patch (`#1661`). (`0.2.8` removed `jax_pmap_shmap_merge` opt-out and added `MultiStep` accumulator `dtype` `#1605`.) `0.2.9` diff: not opened.

### Orbax Checkpointing for Equinox Models
- **`orbax-checkpoint`** — https://github.com/google/orbax/releases | https://pypi.org/project/orbax-checkpoint/
  - Version / Date: `0.12.13` (`2026-11-30`; `0.12.12` on `2026-11-19`).
  - Equinox integration: passing an `eqx.Module` to `PyTreeSave`/`StandardCheckpointHandler` raises `ValueError: Unsupported type: <class 'jax._src.custom_derivatives.custom_jvp'>` on activations/callables. Pattern:
    - Save: `params, static = eqx.partition(model, eqx.is_array_like)` -> save `params` via `ocp.args.PyTreeSave(params)` (or `orbax.checkpoint.v1`).
    - Restore: instantiate `template_model` -> `template_params, static = eqx.partition(template_model, eqx.is_array_like)` -> restore with `ocp.args.PyTreeRestore(template_params)` -> `eqx.combine(restored_params, static)`.
    - Single-GPU file alternative without async/sharding: `eqx.tree_serialise_leaves` / `eqx.tree_deserialise_leaves` (`equinox 0.13.8`).
  - Changes in last 6 months (`0.12.x`, `2026`): `orbax.checkpoint.v1` rollout (`ocp.save`/`ocp.load`, `v1.options` exporting `MemoryProfiler`, `SerializationStatusCallback`, `TransferPriority`, `JsonHandler`; handler resolution reversed to prefer last-registered); `AtomicityOptions` / `AtomicityMode` (`AUTO`, `COMMIT_FILE`, `ATOMIC_RENAME`) and `commit_success.txt` across storage backends; `ArrayHandler(dispatcher_restore_concurrent_bytes=...)`; `NamedShardingMetadata` stores device mesh; `PositionalSharding` removed; protobuf bumped `>= 6.33.5`; `use_replica_parallel=True` with `replica_id=None` raises `ValueError`. Post-`0.12.13` issue `#3843`: P2P emergency fallback `restore(step=K)` rolls back to latest persistent step. Release pages: not opened.

### Grain Data Pipelines (CPU vs On-Device Augmentation)
- **`grain`** — https://github.com/google/grain/releases | https://pypi.org/project/grain/
  - Version / Date: `0.2.19` (`2026-11-13`; `0.2.18` on `2026-06-17`).
  - CPU vs on-device design: Grain executes transforms on CPU only (no GPU execution inside dataset transforms). Multi-process CPU workers run via `.mp_prefetch(grain.MultiprocessingOptions(num_workers=..., per_worker_buffer_size=...))`; async host-to-device staging runs via `grain.experimental.device_put(ds, device, cpu_buffer_size=4, device_buffer_size=2)`.
  - Single RTX 3090 split: decode/crop/resize variable-resolution inputs on CPU in Grain workers to fixed-shape `uint8` batches (4x fewer PCIe bytes than `float32`); run color jitter, blur, solarize, normalization, and JEPA block masking on GPU inside `@jax.jit`.
  - Changes in last 6 months (`0.2.18`–`0.2.19`):
    - `0.2.18` (`2026-06-17`): Prometheus metrics (bytes read, read latency, prefetch depth); non-sequence meta-features in packing; `InterleaveDatasetIterator.start_prefetch()` fix.
    - `0.2.19` (`2026-11-13`): `py_permanently_disable_stats` (`--grain_py_permanently_disable_stats`) to skip stats tree initialization; `HFIterDataset` (checkpointable Hugging Face streaming wrapper with sharding and `set_slice`); sequence/advanced indexing in `MapDataset.slice`; `ElasticIterDatasetIterator` with Orbax handler for shard-count changes; `/grain/python/dataset/source_read_time_us` metric and `pip install git+...` fixes.

### On-Device Augmentation Libraries
- **`dm-pix`** — https://github.com/google-deepmind/dm_pix/releases | https://pypi.org/project/dm-pix/
  - Version / Date: `0.5.0` (`2026-11-04`; `0.4.5` on `2026-06-02`). Not archived.
  - Scope: JAX `jit`/`vmap` color conversions, geometric transforms, interpolation, patch extraction, PSNR/SSIM.
  - Changes in last 6 months (`0.4.5` -> `0.5.0`): CI workflow updates, Python version bumps, `0.5.0` bump (commit diff between `0.4.5` and `0.5.0`: not opened).
- **`augmax`** — https://github.com/khdlr/augmax | https://pypi.org/project/augmax/
  - Version / Date: `0.4.1` (`2025-05-16`; `0.4.0` on `2025-05-15`).
  - Scope: fuses chains of geometric and color transforms into a single warp pass (`jax.tree_util` and `uv` updates in `0.4.x`).
  - Changes in last 6 months: no PyPI release since `2025-05-16` (GitHub commits not opened).

### Profiling Tools
- **`xprof` (`openxla/xprof`)** — https://github.com/openxla/xprof/releases | https://pypi.org/project/xprof/
  - Version / Date: `2.24.x` (`2.24.1`/`2.24.2`, `2026`; PyPI upload dates not opened; `2.25.x` in `xprof-nightly`).
  - Changes in last 6 months (`2.24`–`2.25` nightly): Low-Level Optimizer (LLO) analysis (`get_llo_analysis`, `get_llo_debug_string`, `get_llo_static_analysis`, requires `xprof >= 2.24.0`); custom-call profiling; CLI `get_kernel_stats`; `xparity` CLI for numerical parity verification; JSON stdout with 10 MB spill-to-file guard; dynamic session loading from local filesystem/GCS via URL params without server restart; Trace Viewer V2 memory/palette updates. Release notes: not opened.
- **`jax.profiler` / Perfetto / NVIDIA Nsight Systems (`nsys`)** — https://docs.jax.dev/en/latest/profiling.html
  - Version / Date: `jax 0.12.2` (`2026-12`). `jax.profiler.trace` writes XPlane traces for `xprof` or Perfetto; `nsys` profiles CUDA kernels, cuDNN calls, and PCIe transfers. `jax.profiler` 6-month API diff: not opened.

---

## 3. Measured Speed & Memory: JAX vs PyTorch on RTX 3090 / 4090 / 5090 (5–90M ViTs & Attention)

### Measurements With Code or Stated Hardware Setup

1. **`hengyuan-hu/jax-vs-pytorch` (RTX 4090 — Transformer training throughput)**
   - Link: https://github.com/hengyuan-hu/jax-vs-pytorch
   - Date / Versions / Batch size / XLA flags: not opened (absent from search summary).
   - Measured throughput (units not opened; higher = more throughput):
     - `float32`: PyTorch eager `~672`; PyTorch `torch.compile` `~736` (`1.10x`); **JAX `~797` (`1.19x` vs PyTorch eager)**.
     - `float16` / `bfloat16`: PyTorch eager `~991` / `~982`; PyTorch `torch.compile` `~1287` / `~1273` (`~1.30x`); PyTorch `F.scaled_dot_product_attention` eager `~1425` (fp16) / `~1435` (bf16); `torch.compile` + FlashAttention regressed to `~1170`–`1176`.
   - Omissions: JAX `float16`/`bfloat16` and memory were not benchmarked by the author. Repo code/README: not opened.

2. **`phlippe/uvadlc_notebooks_benchmarking` — UvA DL Tutorial 15: Vision Transformer (RTX 3090)**
   - Links: https://github.com/phlippe/uvadlc_notebooks_benchmarking | https://uvadlc-notebooks.readthedocs.io/
   - Date / Versions / Batch size / XLA flags: pre-2025 tutorial baseline; JAX/PyTorch versions, param count (CIFAR-10 ViT), batch size, VRAM, and XLA flags: not opened.
   - Measured wall time (200 epochs, CIFAR-10, 1x RTX 3090):
     - **JAX + Flax**: `27m 10s` (`~1.06x` wall-time ratio; tutorial text states `~1.1x`).
     - **PyTorch Lightning (eager, no `torch.compile`)**: `28m 40s`.

3. **MPX Paper — `arXiv:2507.03312` (`mixed_precision_for_JAX`, JAX + Equinox only, no PyTorch baseline)**
   - Links: https://arxiv.org/abs/2507.03312 | https://github.com/Data-Science-in-Mechanical-Engineering/mixed_precision_for_JAX
   - Date / Version: `2025-07`, `mixed-precision-for-JAX 0.1.7`/`0.1.8`; JAX version, batch sizes, and XLA flags: not opened.
   - Measured (JAX + Equinox MPX mixed precision vs `float32`):
     - **RTX 4070 (12 GB, Ada Lovelace), CIFAR-100 ViT**: **`1.8x` VRAM reduction**, **`1.7x` wall-time speedup** (attributed to memory-bandwidth reduction).
     - **4x H100 (96 GB NVLink), ImageNet-1k ViT-Base (`dim=768`, `mlp=3072`, ~86M params)**: `~1.7x`–`2.0x` speedup.
   - Source note: numbers from search summary of paper evaluation text; PDF tables not opened.

4. **`jax-ml/jax` Issue `#24934` — "[GPU] FlashAttention performance lags behind PyTorch"**
   - Link: https://github.com/jax-ml/jax/issues/24934
   - Date / Versions: `2024–2026` thread; JAX/PyTorch versions, batch sizes, sequence lengths, and table values: **not opened**.
   - Setup noted in summary: compares JAX naive, JAX `dot_product_attention(implementation="cudnn")`, JAX Pallas FA, and PyTorch FlashAttention (eager/compiled) on H100 and GeForce GPUs (including RTX 5090 comments); references `--xla_gpu_enable_triton_softmax_fusion=true`, `--xla_gpu_enable_cudnn_fmha=true`, and `openxla/tokamax`.

5. **Keras 3 Benchmarks (NVIDIA A100 40 GB — NOT RTX 3090/4090/5090)**
   - Link: https://keras.io/getting_started/benchmarks/
   - Date / Versions / XLA flags: not opened; PyTorch backend ran eager (no `torch.compile`).
   - Measured (Segment Anything ViT workflow, A100 40 GB):
     - `fit` (`batch_size=1`): JAX `361.69 ms/step`, TF `355.25 ms/step`, PyTorch eager `1388.87 ms/step`.
     - `predict` (`batch_size=4`): JAX `376.34 ms/step`, TF `438.50 ms/step`, PyTorch eager `1720.96 ms/step`.

6. **Attention Kernel Repositories (Benchmarks Exist, Not RTX 3090/4090/5090 5–90M ViT)**
   - `nebius/kvax` (https://github.com/nebius/kvax, Triton FlashAttention-2 for JAX, requires `triton==3.1`, `jax-triton==0.2.0`): targets LLM sequence lengths (8K–128K) on H100/datacenter GPUs; numbers not opened.
   - `kyutai-labs/flash-attn3-jax` (https://github.com/kyutai-labs/flash-attn3-jax): FlashAttention-3 targets Hopper (`sm_90`), not Ampere (`sm_86`).
   - `NVIDIA/TransformerEngine` (https://github.com/NVIDIA/TransformerEngine): includes `benchmark_attention.py` for PyTorch vs JAX Flax; RTX 3090/4090/5090 tables not opened.
   - `openxla/tokamax` (https://github.com/openxla/tokamax): OpenXLA TPU/GPU attention and MoE kernel library with benchmarking/autotuning harness; Ampere `sm_86` numbers not opened.

### Illustrative / No-Code Claims
- `tensorrigs.com`, `spheron.network`, `axiomi.si` (`2025–2026`): claim "PyTorch `torch.compile` lands within ~10% of JAX on RTX 4090" and "30%–60% throughput gain over eager". **No code, no batch size, no JAX version, no XLA flags — illustrative / unverified.**

---

## 4. Ampere (`sm_86`, RTX 3090) Issues With JAX / XLA

### CUDA 12 Deprecation & cuDNN / cuBLAS Version Mismatches
- **CUDA 12 wheel cutoff at `jax 0.12.2`** — https://github.com/jax-ml/jax/discussions/31964 (`2025`–`2026`, target `2026-12-15`) | https://docs.jax.dev/en/latest/installation.html
  - RFC `#31964` targeted `jax 0.12.2` to stop publishing CUDA 12 wheels (already-published CUDA 12 wheels remain on PyPI).
  - CUDA 13 wheels require CUDA `>= 13.0`, cuDNN `>= 9.12` and `< 10.0`, NCCL `>= 2.18`, and a CUDA 13 NVIDIA host driver. Ampere (`sm_86`) stays supported; Maxwell, Pascal, and Volta were dropped by CUDA 13.
  - CUDA 12 wheels (`jax 0.10`–`0.12.1`) require cuDNN `>= 9.10.2`.
  - Mismatch errors (`Loaded runtime CuDNN library: X but source was compiled with: Y` or `libcublas`/`libcusparse` init failure) occur when `LD_LIBRARY_PATH` mixes system CUDA/cuDNN with `jax[cuda12]`/`jax[cuda13]` pip wheels.

### cuDNN Fused Attention (`jax.nn.dot_product_attention`) Edge Cases
- **`jax-ml/jax#42929`** — https://github.com/jax-ml/jax/issues/42929 (date/version/status: not opened):
  - All-masked (`-inf`) rows in additive attention bias return `NaN` with `implementation="xla"` vs `0.0` with `implementation="cudnn"`.
- **`jax-ml/jax#29605`** — https://github.com/jax-ml/jax/issues/29605 (date/version/status: not opened):
  - `jax.nn.dot_product_attention(..., implementation="cudnn")` fails under `jax.vmap` (`_dot_product_attention_fwd_batcher` error); `implementation="xla"` succeeds.
- **`jax-ml/jax#22546`** — https://github.com/jax-ml/jax/issues/22546 (fixed; date/version not opened):
  - Compute-capability guard checked `compute_cap not in (80, 90)` instead of a range check, rejecting Ampere `sm_86` (RTX 3090).
- **CUDA graph capture (`CUDNN_STATUS_EXECUTION_FAILED` / `Failed to capture gpu graph`)** — `jax-ml/jax` issues (`2025–2026`, issue numbers not opened):
  - Triggered when XLA command buffers capture cuDNN `dot_product_attention` or custom calls; workaround: `XLA_FLAGS="--xla_gpu_enable_command_buffer=false"` or switching away from `implementation="cudnn"`.

### Autotune Crashes, Triton GEMM, & Codegen on Ampere
- **Autotuner failures (`INTERNAL: Autotuning failed for HLO` / `NOT_FOUND: No valid config found`)** — `jax-ml/jax` & `openxla/xla` issues (`2025–2026`, issue numbers not opened) | https://openxla.org/xla/persisted_autotuning
  - Affects `__cublas$gemm` and Triton GEMM fusions. Workarounds: `XLA_FLAGS="--xla_gpu_autotune_level=0"` (disables autotuning), `--xla_gpu_autotune_level=3`, or `--xla_gpu_enable_triton_gemm=false`.
  - OpenXLA formalized `--xla_autotune_cache_dir` in `2026` to persist per-fusion autotune caches across runs.
  - Note on `jax-ml/jax#35515` (https://github.com/jax-ml/jax/issues/35515, `jax/jaxlib 0.9.0`, RTX 4090, `No valid config found for Triton GEMM`): closed as hardware failure on reporter's GPU, not an XLA software bug.
- **`patrick-kidger/equinox#1166`** — https://github.com/patrick-kidger/equinox/issues/1166 (date/version: not opened):
  - `JaxRuntimeError: INTERNAL: No reference output found!` in XLA `conv_algorithm_picker.cc` during `eqx.nn.Conv1d`/`Conv2d` autotuning (reported on Pascal/Volta GPUs such as GTX 1060 / V100 or mismatched cuDNN wheels).
- **`openxla/xla#51576`** — https://github.com/openxla/xla/issues/51576 (`2026-10`, reported on Ampere `sm_86`):
  - Duplicate scatter operations inside `while` loop carries fail CSE because loop-carry additions fold into scatter operands prematurely.
- **`openxla/xla#35360`** — https://github.com/openxla/xla/issues/35360 (`2025-12`):
  - Command-buffer regression on Ampere+ GPUs with collective operations (`NEVER_UPDATE` vs `ALWAYS_UPDATE` VA remapping).

### `bfloat16` vs `TF32` Matmul Precision Defaults
- **Default on Ampere (`sm_86`)** — https://docs.jax.dev/en/latest/jax.lax.html (`jax 0.12.x`, `2026`):
  - `jax_default_matmul_precision` defaults to `"default"` (`None` / `Precision.DEFAULT`), executing `float32` matmuls/convs as **TF32** (10-bit mantissa, `float32` accumulate) on Ampere GPUs (`"high"` / `"tensorfloat32"` also maps to TF32 on GPU).
  - IEEE `float32` requires `jax.config.update("jax_default_matmul_precision", "highest")` (or `JAX_DEFAULT_MATMUL_PRECISION=highest`, or per-op `DotAlgorithmPreset.F32_F32_F32`). `DotAlgorithmPreset` (`BF16_BF16_F32`, `TF32_TF32_F32`, `F32_F32_F32`) avoids device-dependent string defaults.
- **`jax-ml/jax#34917`** — https://github.com/jax-ml/jax/issues/34917 (fixed `2026-02`, commit `e9ada06`):
  - Setting `jax_default_matmul_precision` to `"tensorfloat32"`, `"high"`, or `"highest"` crashed `jax.lax.scan` on GPU with `RuntimeError: INTERNAL: an unsupported value or parameter was passed to the function`.

### Memory Preallocation Behaviour (24 GB VRAM)
- **Default `"0.75+"` policy** — https://docs.jax.dev/en/latest/gpu_memory_allocation.html (`jax 0.12.x`, `2026`):
  - JAX preallocates 75% of GPU VRAM (~18 GB on RTX 3090) on first array op and grows dynamically up to 100% as needed.
  - Env var name: `XLA_CLIENT_MEM_FRACTION` (`XLA_PYTHON_CLIENT_MEM_FRACTION` remains supported). Must be exported before `import jax`.
  - `XLA_PYTHON_CLIENT_PREALLOCATE=false` disables upfront reservation (increases fragmentation OOM risk). `XLA_PYTHON_CLIENT_ALLOCATOR=platform` delegates to the CUDA driver allocator (frees back to OS/driver, adds per-allocation driver overhead).

---

## 5. World-Model & Planning Libraries (JAX vs PyTorch-Only)

### JEPA World Models & Latent Planners

| Project | Paper / Date | Code Link | Framework | Licence | Status / Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **LeWorldModel (upstream)** | `arXiv:2603.19312` (`2026-03`, NeurIPS 2026) | https://github.com/lucas-maes/le-wm | **PyTorch only** | MIT | Pixel ViT + predictor + SIGReg + CEM latent planner. |
| **LeWorldModel (JAX port)** | `2026` (commit date: not opened) | https://github.com/dhidary/le-wm-jax | **JAX + Equinox** | MIT | Port of `lucas-maes/le-wm`; Safetensors weights on https://huggingface.co/DavidHidary/lewm-jax ; CPU/TPU parity tests. |
| **INTACT** | `arXiv:2607.26056` (`2026-07`, rev. `2026-12`) | https://github.com/Roboparty/INTACT-JEPA (mirror `zju3dv/INTACT-JEPA`) | **PyTorch only** | MIT | Search-free intent-to-action JEPA (~3–5 ms forward pass, optional `Guarded A` verification — from abstract/summary; body not opened). No JAX port found. |
| **V-JEPA 2 / V-JEPA 2-AC / 2.1** | `2025`–`2026` | https://github.com/facebookresearch/vjepa2 | **PyTorch only** | MIT (+ Apache-2.0 utils) | Includes `vjepa2_ac_vit_giant` + CEM notebook (`energy_landscape_example.ipynb`). Partial JAX encoder port in `jax-ml/bonsai` (`bonsai/models/vjepa2`, Apache-2.0; AC predictor status not opened). |
| **EB-JEPA** | `arXiv:2602.03604` (`2026-02-03`, v3 `2026-04-08`) | https://github.com/facebookresearch/eb_jepa | **PyTorch only** | Apache-2.0 | Image, video, AC-video world model + planning. No JAX port found (`sugolov/jepax` roadmap only). |
| **DINO-WM** | `2024`–`2025` | https://github.com/gaoyuezhou/dino_wm | **PyTorch only** | not opened | Frozen DINOv2 + ViT predictor + CEM. No JAX port found. |
| **JEPA4R** | `arXiv:2611.19771` (`2026-11`) | https://github.com/AIGeeksGroup/JEPA4R | **PyTorch primary** (JAX/Flax eval sub-interpreter) | Apache-2.0 | 4D point-cloud JEPA + SIGReg trained in PyTorch 2.8+; JAX/Flax isolated to latent DQC policy/eval. |

### JAX Tree Search (`mctx` & Alternatives)
- **`google-deepmind/mctx`** — https://github.com/google-deepmind/mctx
  - Version / Date: `0.0.6` (`2025-09-02`; `jax.tree.map` update). Licence: not opened.
  - Scope: batched JAX MCTS (AlphaZero, MuZero, Gumbel MuZero).
- **`jcbmrshll/mctx-az`** — https://github.com/jcbmrshll/mctx-az
  - Version / Date / Licence: not opened. Fork adding subtree persistence.
- **`tinker495/JAxtar`** — https://github.com/tinker495/JAxtar
  - Version / Date / Licence: not opened. JAX A* / heuristic graph search.
- **`sotetsuk/pgx`** (https://github.com/sotetsuk/pgx) & **`instadeepai/jumanji`** (https://github.com/instadeepai/jumanji): JAX environment suites paired with `mctx` (versions/dates/licences not opened).

### JAX MPC, CEM / MPPI, & Latent MBRL Libraries
- **`vincekurtz/hydrax`** — https://github.com/vincekurtz/hydrax
  - Version / Date: git-only (no PyPI release); commit date: not opened. Licence: MIT.
  - Scope: GPU-parallel sampling-based MPC in JAX + MuJoCo MJX: MPPI, CEM, Predictive Sampling, DIAL-MPC, MTP, and Evosax integration.
- **`evosax`** — https://github.com/RobertTLange/evosax | https://pypi.org/project/evosax/
  - Version / Date: `0.3.2` (`2026-10-11`). Licence: not opened.
  - Scope: JAX evolution strategies (CEM, CMA-ES, OpenES) usable for latent-space planning over an Equinox JEPA predictor without MJX.
- **`LeCAR-Lab/dial-mpc`** — https://github.com/LeCAR-Lab/dial-mpc
  - Version / Date: not opened. Licence: Apache-2.0.
  - Scope: JAX + Brax/MJX diffusion-annealing sampling MPC.
- **`iit-DLSLab/mpx`** — https://github.com/iit-DLSLab/mpx
  - Version / Date: not opened. Licence: BSD-3-Clause.
  - Scope: JAX + MJX parallel-scan multiple-shooting SQP MPC (distinct from RWTH Aachen's `mixed-precision-for-JAX` package `mpx`).
- **`trio-cmu/Global-MPPI`** — https://github.com/trio-cmu/Global-MPPI
  - Version / Date / Licence: not opened. JAX + MJX KernelSOS global search + MPPI/DIAL-MPC (Push-T, cube reorientation).
- **`jlehtomaa/jax-mppi`** — https://github.com/jlehtomaa/jax-mppi
  - Version / Date / Licence: not opened. JAX `lax.scan`/`vmap` MPPI + CEMPPI.
- **`ShaneFlandermeyer/tdmpc2-jax`** — https://github.com/ShaneFlandermeyer/tdmpc2-jax
  - Version / Date: not opened. Licence: MIT.
  - Scope: JAX + Flax port of TD-MPC2 (`nicklashansen/tdmpc2`, PyTorch, MIT) with JIT-compiled latent world model + MPPI planning.

---

## 6. Text-Embedding Models & Language Models in JAX (24 GB Co-Residency Budget)

`huggingface/transformers` `5.0.0` (`2026-01-26`) removed Flax. Loader paths below do not use `transformers` Flax modules.

### JAX Model Loaders / Zoos (`2026`)
- **`RhizomeResearch/meristax`** — https://github.com/RhizomeResearch/meristax | https://pypi.org/project/meristax/
  - Version / Date: `3.0.0+` (`2026-12`, renamed from `equimo 2.8.2`; Python 3.12–3.14).
  - Stack: JAX + **Equinox**. `meristax.vision` (ViT, DINOv2, ConvNeXt V2, TIPS, SigLIP 2 ports), `meristax.language` (text encoders, SentencePiece, CLIP BPE), SAM 3.1 text encoder, LoRA/DoRA. Converted weights under `RhizomeResearch` on Hugging Face retain upstream licences (library `LICENSE` file: not opened).
- **`xquantize/eqx-zoo`** — https://github.com/xquantize/eqx-zoo
  - Version / Date / Licence: not opened.
  - Stack: JAX + **Equinox**. Ports of Llama, Qwen2, Qwen3, and Gemma with Hugging Face weight loading/saving and PyTorch forward + backward numerical verification.
- **`google-deepmind/gemma`** — https://github.com/google-deepmind/gemma | https://pypi.org/project/gemma/
  - Version / Date: `gemma 4.0.1` (`2026`). Licence: not opened directly.
  - Stack: JAX + Flax (with `gemma_penzai` utilities). Supports Gemma 2, Gemma 3, and Gemma 4.
- **`jax-ml/bonsai`** — https://github.com/jax-ml/bonsai
  - Version / Date: `2026`, unversioned. Licence: Apache-2.0.
  - Stack: JAX + Flax. Models: Qwen 3 (ready), Gemma 3 (in progress), `vjepa2` (included), DINOv3, Mamba-2, umT5; SigLIP 2 / CLIP tracked in issues/PRs.
- **`erfanzar/EasyDeL`** — https://github.com/erfanzar/EasyDeL | https://pypi.org/project/easydel/
  - Version / Date: `0.3.0` (`2026-07-27` PyPI release). Licence: not opened.
  - Stack: JAX + Flax. Supports Qwen3/3.5, Gemma 3/4, SmolLM3, SigLIP, and ModernBERT (ModernBERT module file not opened).
- **`google/tunix`** — https://github.com/google/tunix | https://pypi.org/project/google-tunix/
  - Version / Date: `google-tunix 0.1.8` (`2025–2026`, release date not opened). Licence: Apache-2.0.
  - Stack: JAX LLM post-training (SFT, DPO, PPO, GRPO) supporting Gemma, Qwen, and Llama checkpoints.

### A. Text / Multimodal Embedding Options (Distilling JEPA Against Text Embeddings)

| Model & Link | Params | Release Date | Weight Licence | JAX / Flax / Equinox Loader Status | Approx. `bf16` Weights |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SigLIP 2** (`B/16`, `L`, `So400M`) — https://arxiv.org/abs/2502.14786 \| https://github.com/google-research/big_vision | 86M / 303M / 400M (vision) + text tower | `2025-02-20` | **Apache-2.0** | **JAX/Flax** in `google-research/big_vision` (`README_siglip2.md`); **Equinox** in `RhizomeResearch/meristax 3.0.0+`; Flax in `EasyDeL 0.3.0` | ~0.4–1.8 GB (text tower <0.5 GB) |
| **EmbeddingGemma 2** — https://huggingface.co/google/embeddinggemma-2 | 740M total; **270M text-only** / 440M text+vision modular load | `2026-10-06` | **Apache-2.0** | Gemma 4 architecture; JAX ecosystem via `google-deepmind/gemma 4.0.1` / `EasyDeL 0.3.0` (EmbeddingGemma 2 checkpoint loader script: **not opened**) | ~0.54 GB (270M text-only) / ~1.5 GB (740M) |
| **EmbeddingGemma 1** — https://huggingface.co/google/embeddinggemma-300m | 308M | `2025-09` | Gemma Terms of Use (click-through) | Gemma 3 / T5Gemma architecture; JAX/Flax via `google-deepmind/gemma` ecosystem (loader script: **not opened**) | ~0.62 GB |
| **Qwen3-Embedding-0.6B** — https://huggingface.co/Qwen/Qwen3-Embedding-0.6B \| https://arxiv.org/abs/2506.05176 | 0.6B | `2025-06` | **Apache-2.0** | **Equinox** Qwen3 port in `xquantize/eqx-zoo`; **Flax** Qwen3 in `jax-ml/bonsai` and `EasyDeL 0.3.0` (pooling head wiring: not opened) | ~1.2 GB |
| **ModernBERT-base / large** — https://huggingface.co/answerdotai/ModernBERT-base \| https://arxiv.org/abs/2412.13663 | 149M / 395M | `2024-12` | **Apache-2.0** | PyTorch upstream; Flax listed in `EasyDeL` (module file not opened; no Equinox port confirmed) | ~0.30 / ~0.79 GB |

### B. Language Model Options (Language Decoder on a Frozen Latent)

| Model & Link | Params | Release Date | Weight Licence | JAX / Flax / Equinox Loader Status | Approx. `bf16` Weights |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen3-0.6B / Qwen3-1.7B** — https://github.com/QwenLM/Qwen3 | 0.6B / 1.7B | `2025` | **Apache-2.0** | **Equinox**: `xquantize/eqx-zoo` (fwd+bwd matched to PyTorch). **Flax**: `jax-ml/bonsai` (ready), `EasyDeL 0.3.0`, `google-tunix 0.1.8` | ~1.2 GB / ~3.4 GB |
| **Gemma 3 270M / 1B** — https://huggingface.co/google/gemma-3-270m \| https://github.com/google-deepmind/gemma | 270M / 1B | `2025-08` (270M) / `2025-03` (1B) | Gemma Terms of Use | **Flax**: `google-deepmind/gemma 4.0.1`, `google-tunix 0.1.8`, `EasyDeL 0.3.0`, `jax-ml/bonsai` (in progress). **Equinox**: `xquantize/eqx-zoo` (Gemma family; 270M status not opened) | ~0.54 GB / ~2.0 GB |
| **Gemma 4 E2B / E4B** — https://huggingface.co/collections/google/gemma-4 | E2B (~2B active) / E4B (~4B active; total incl. per-layer embeddings: not opened) | `2026-04-02` | **Apache-2.0** | **Flax**: `google-deepmind/gemma 4.0.1`, `EasyDeL 0.3.0`. No Equinox port confirmed. | ~4+ GB (E2B active; total incl. PLE not opened) |
| **SmolLM2 (135M / 360M / 1.7B)** — https://github.com/huggingface/smollm | 135M / 360M / 1.7B | `2024-10-31` | **Apache-2.0** | Llama architecture; compatible with Llama Equinox/Flax loaders (`xquantize/eqx-zoo`, `EasyDeL`; SmolLM2 test not opened) | ~0.27 / ~0.72 / ~3.4 GB |
| **SmolLM3-3B** — https://github.com/huggingface/smollm | 3B | `2025-07-08` | **Apache-2.0** | **Flax**: `EasyDeL 0.3.0` (GQA + NoPE layers). No Equinox port confirmed. | ~6.0 GB |

- **24 GB co-residency arithmetic**: A frozen 5–90M ViT JEPA encoder takes ~0.01–0.18 GB in `bf16` (excluding batch activations). Pairing with `Qwen3-0.6B` (~1.2 GB), `Gemma 3 270M` (~0.54 GB), or `SigLIP 2` / `EmbeddingGemma 2` 270M text module (~0.54 GB) leaves ~18–22 GB for projector weights, optimizer states, KV cache, and activations under JAX's default `0.75+` allocator policy.
