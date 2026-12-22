# Recent JAX tooling and JAX-JEPA state

Collected 2026-12-21/22 by web search, GitHub, PyPI, arXiv and Hugging Face APIs. Ranked for `ideas/06-ladder.md`: a very small model, text and/or 32x32 image in, answer embedding predicted, small mouth for text and/or image.

**Nothing here was run by me.** Labels:
- **[code read]**: I read the source file; behaviour not executed.
- **[measured]**: the source reports a measurement and has public code or a stated setup. The number is theirs.
- **[claimed]**: the author says so; no measurement or code checked.
- **[not verified]**: could not be confirmed.

Repo dates are the last commit from the GitHub API. Package versions and dates are from PyPI. "PyTorch" marks reference-only items.

## (a) The 10 most useful findings

| # | Finding | Why it matters here |
|---|---|---|
| 1 | The JAX release after 0.12.2 will refuse to run its CUDA 12 build on Ampere | The project venv uses `jax_cuda12_plugin` on a 3090 |
| 2 | eqx-zoo: small LMs and embedding models as Equinox modules | SmolLM2-135M, Qwen3-0.6B and four small embedders, no PyTorch at run time |
| 3 | SIGReg exists in several JAX repos, and jepax's version is scaled differently from the reference | A weight copied from LeJEPA or LeWM is wrong by a factor of batch size in jepax |
| 4 | EmbeddingGemma 2 puts text and images in one 768-d space, Apache-2.0, not gated, JAX port exists | One teacher for "ball left" as words and as picture |
| 5 | Left/right text embeddings stay almost collinear even after training with images | Directly tests the first doubt in `06-ladder.md` |
| 6 | A tiny two-encoder model does learn left/right on synthetic scenes; label variety drives it | Closest published match to levels 1 and 2 |
| 7 | JAX TRM code with `lax.scan`, halting and gradient truncation | Pattern for the thinking loop that Trader lacks |
| 8 | Two TRM diagnostics: run far past the trained step count, and swap states between inputs | Tests for level 3 that accuracy alone cannot give |
| 9 | VL-JEPA: no official code found; JEPO is a public PyTorch reimplementation with ablations | Loss and freezing choices for predicting an answer embedding |
| 10 | vmap training of many small models: measured numbers, but none on a 3090 and no maintained library to adopt | The Trader-note sketch remains the right start; it must be timed locally |

### 1. CUDA 12 wheels and the 3090

- JAX changelog, section "Unreleased" (above 0.12.2): CUDA 12 wheels support pre-Ampere GPUs only and "raise an error on Ampere (`sm_80`) and newer GPUs"; use `jax[cuda13]`. [CHANGELOG](https://github.com/jax-ml/jax/blob/main/CHANGELOG.md)
- Implemented in [PR 43691](https://github.com/jax-ml/jax/pull/43691), merged 2026-12-21. The check can be bypassed with `JAX_SKIP_CUDA_CONSTRAINTS_CHECK`. It is not listed for 0.12.2, so the installed version should be unaffected; not tested.
- CUDA 13 wheels need driver >= 580 ([install docs](https://github.com/jax-ml/jax/blob/main/docs/installation.md)). This machine has 580.196.07 (`/proc/driver/nvidia/version`). `jax-cuda13-plugin` 0.12.2 is on PyPI (2026-12-21).
- A commenter on [issue 40633](https://github.com/jax-ml/jax/issues/40633) reports jax 0.11.2 correct on a 3090 Ti, driver 580.173.02, with both cuda12 and cuda13 (76/76 probes). [measured, other card and version]
- Action: move the venv to `jax[cuda13]` before the next JAX upgrade, and rerun the smoke test.

### 2. eqx-zoo

- [xquantize/eqx-zoo](https://github.com/xquantize/eqx-zoo), Apache-2.0, last commit 2026-12-06, PyPI 0.3.7 (2026-11-26). Requires equinox >= 0.12, jax >= 0.5.
- README lists as checked against Hugging Face outputs: SmolLM2-135M, SmolLM2-360M, Qwen3-0.6B, Qwen3.5-0.8B (language part), Gemma 3 270M; embedders all-MiniLM-L6-v2, bge-small-en-v1.5, multilingual-e5-small/base, Qwen3-Embedding-0.6B. LoRA for most of the LMs. [claimed; tests exist, not run]
- EmbeddingGemma is not in its list.
- The README notes that JAX float32 matmuls may use TF32 on recent NVIDIA GPUs. Set `jax_default_matmul_precision=highest` when comparing embeddings with a reference.
- The project is three months old with 7 stars. Compare a few embeddings with sentence-transformers before relying on it.

### 3. SIGReg in JAX, and a scaling trap

| Repo | Framework, licence, last commit | Tests | Times batch size N? |
|---|---|---|---|
| [leungchristopher/lejax](https://github.com/leungchristopher/lejax) `ljx/losses/sigreg.py` | Flax, no licence file, 2026-07-29 | `test_sigreg.py` | yes; also has a closed-form version |
| [dhidary/le-wm-jax](https://github.com/dhidary/le-wm-jax) `le_wm_jax/modules.py` | Equinox, MIT, 2026-11-26 | parity script | yes |
| [ecntu/min-lejepa](https://github.com/ecntu/min-lejepa) `main.py` | Flax NNX, no licence, 2026-05-19 | none seen | yes |
| [Maharishiva/tinycraft-jepa](https://github.com/Maharishiva/tinycraft-jepa) | Flax NNX, MIT, 2026-10-13 | `tests/test_port.py` compares with a transcription of the reference | not read |
| [sugolov/jepax](https://github.com/sugolov/jepax) `jepax/losses.py` | Equinox, Apache-2.0, 2026-05-05 | yes | **no** |

- [code read] The LeJEPA reference ([MINIMAL.md](https://github.com/galilai-group/lejepa/blob/main/MINIMAL.md), PyTorch) multiplies the statistic by N. jepax's `epps_pulley` does not. It follows the BCS loss in [facebookresearch/eb_jepa](https://github.com/facebookresearch/eb_jepa) (PyTorch, last push 2026-07-17), with the same default weight of 10.
- My arithmetic: weight_jepax = N x weight_reference. At N = 128, LeWM's 0.09 is about 11.5 in jepax terms, close to its default of 10. Changing the batch size changes the reference loss strength but not jepax's.
- Repos without a licence file: read them, do not copy them. jepax and le-wm-jax are the copyable ones. le-wm-jax lists torch and transformers as dependencies, so take the class, not the package.
- tinycraft-jepa measured the limit of SIGReg: per-dimension std 1.03 and kurtosis 2.99, but effective rank only 51 of 192. [measured, single seed, A100] Log effective rank as well as per-dimension std.

### 4. EmbeddingGemma 2

- [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2): created 2026-09-14, 744M parameters, Apache-2.0, not gated (Hugging Face API).
- JAX/Equinox port: [RhizomeResearch/meristax](https://github.com/RhizomeResearch/meristax) (formerly Equimo), MIT, 3.0.0 on PyPI 2026-12-19. Text, image, audio and video into one 768-d space, truncatable to 512, 256 or 128. [claimed; docs read, not run]
- Use offline as a teacher for both the caption and the rendered card. Whether it separates left from right, or reads 32x32 drawings at all, is **not verified**.

### 5. Do text embeddings separate left from right?

No published left/right minimal-pair test of general text embedding models (Qwen3-Embedding, EmbeddingGemma, bge) was found. Nearest evidence:

- [arXiv 2611.05565](https://arxiv.org/abs/2611.05565) (2026-11-03), code [mahdims/vl-spatial-moment](https://github.com/mahdims/vl-spatial-moment) (MIT). CLIP-style models trained from scratch, three seeds per setting. Cosine between "left" and "right" caption embeddings: 0.998 with no relational captions, 0.987 with all captions relational, range 0.794-0.998. Left/right matching stayed at chance (0.481-0.510). [measured]
- Same paper: in ten public encoders, left/right can be read from the *image* vector by a linear probe at 0.77-0.99, while native image-text similarity stays at chance in nine of them. High cosine does not mean the information is absent.
- [Jina blog, 2024-12-17](https://jina.ai/news/text-embeddings-fail-to-capture-word-order-and-how-to-fix-it/): "She flew from Paris to Tokyo" vs "She drove from Tokyo to Paris" 0.9439 (Jina model) and 0.9319 (bge-base-en-v1.5); 0.8650 and 0.8674 after fine-tuning with hard negatives. One sentence pair, and the verb also changes. [measured, n = 1]
- [arXiv 2608.10216](https://arxiv.org/abs/2608.10216) (2026-08-10): "withhold the study drug" vs "administer the study drug" 0.9608. With word overlap controlled, the two best of nine embedding set-ups separated reversals from paraphrases at AUROC 0.79-0.90. So the choice of teacher matters. [measured]

Action: on the real cards, measure the cosine **and** a linear probe for direction, on raw teacher embeddings. Subtracting the mean embedding before the cosine is worth including.

### 6. A tiny model that learns left/right

- [arXiv 2601.12809](https://arxiv.org/abs/2601.12809) (v2 2026-05-26, ICML 2026). Small text and vision transformers trained with a CLIP-style loss on synthetic one- and two-object scenes.
- 98% on unseen object pairs in 4x4 images with 20 object types and 10 images per pair. More object types helped more than more layouts. [measured; no code link found in the paper]
- Removing the attention contribution from positional embeddings brought left/right accuracy to about chance.
- For the cards: make many object types early, and hold out pairs. Keep positional embeddings in both encoders.
- This and finding 5 point in different directions. The toy corpus is made only of relations; the large corpus lets the loss succeed without them. Cards from recipes are nearer to the toy case.

### 7. Recursive models in JAX

| Repo | Framework, licence, last commit | State |
|---|---|---|
| [alec-tschantz/trm-jax](https://github.com/alec-tschantz/trm-jax) | Equinox, no licence, 2025-12-01 | Scan loops, `filter_checkpoint`, stop-gradient warm-up cycles, halting with exploration [code read]. Data loader imports torch; evaluation calls `device_put_replicated`, removed in JAX 0.10.0. No results given |
| [ecntu/trm-jax](https://github.com/ecntu/trm-jax) | Flax NNX, no licence, 2026-05-28 | 693-line `main.py`: scan, halting loss, EMA. README shows accuracy rising with test-time steps on Sudoku-Extreme, checkpoint published [measured, TPU] |
| [SpiegelSpike02/latent-factor-recurrent-model](https://github.com/SpiegelSpike02/latent-factor-recurrent-model) | Flax NNX, no licence, 2026-05-31 | TRM and URM baselines, tests, `jax[cuda13]`. No results in README |
| [pshdrugdiscoveryai/JAX-TRM](https://github.com/pshdrugdiscoveryai/JAX-TRM) | MIT, 2026-01-19 | Small; the only TRM port found with a licence. Code not read |
| [neverix/hrm-jax](https://github.com/neverix/hrm-jax) | Apache-2.0, 2025-08-06 | HRM port, evaluates converted checkpoints: maze 99%, sudoku 27% [claimed] |
| [1kaiser/grainloop-edge](https://github.com/1kaiser/grainloop-edge) | Flax NNX, MIT, 2026-12-07 | 282k-parameter looped ViT with early exit when the output stops changing [measured, 212 images] |

- The official TRM repo ([SamsungSAILMontreal/TinyRecursiveModels](https://github.com/SamsungSAILMontreal/TinyRecursiveModels), PyTorch, MIT) is now archived.
- [arXiv 2611.23677](https://arxiv.org/abs/2611.23677) (2026-11-18), "Simpler Tiny Recursive Models": one state and one update instead of TRM's two of each. The state is a moving average with several rates. +3.8 points over TRM on Sudoku-Extreme, two seeds. TRM's accuracy fell late in training and theirs did not. Code promised on acceptance, **not available**. [measured by the authors]
- For the first thinking loop, one state is the simpler design. The same paper cites a drop from 87.4% to 71.9% when TRM is reduced to one state without the averaging.

### 8. Tests for thinking steps

- [arXiv 2609.26487](https://arxiv.org/abs/2609.26487) (2026-09-22): running TRMs 512 steps instead of 16 raised solved puzzles from 59.2% to 87.5% (attention) and 74.4% to 91.9% (MLP). The state moves much less after the first correct answer. [measured] So evaluate at 1, 2, 4 and also far beyond, and log the change in z per step.
- [arXiv 2612.19236](https://arxiv.org/abs/2612.19236) (2026-12-11), [code](https://github.com/usafhulk/trm-outer-step-swaps): models whose answers appear at the same step can depend on the carried state in quite different ways. Swapping the carried state between two inputs shows it. A model that sees all relations at once can solve the chain in one pass. [measured]
- For level 3: "accuracy rises with steps" does not prove step-by-step deduction. Add the state-swap test.

### 9. Predicting an answer embedding

- VL-JEPA, [arXiv 2512.10942](https://arxiv.org/abs/2512.10942) (v2 2026-02-02). No code link in the paper, no `facebookresearch/vl-jepa` repo, none in the GitHub searches. Official code: **not found**.
- Design facts from the paper: bi-directional InfoNCE, not SIGReg, which is left to future work; answer encoder starts from EmbeddingGemma-300M and trains at 0.05x learning rate; shared space 1,536-d. Against token prediction with the same vision encoder and data: 14.8 vs 7.1 CIDEr and 41.0% vs 27.2% top-5 after 15M samples. [measured by the authors, no code]
- [baoware/jepo](https://github.com/baoware/jepo) (PyTorch, MIT, 2026-12-20; [arXiv 2612.21055](https://arxiv.org/abs/2612.21055), AAAI 2027): small VL-JEPA reimplementation with checkpoints, frozen V-JEPA 2 encoder, last 8 layers of Llama-3.2-1B, EmbeddingGemma-300M or Qwen3-Embedding-0.6B as answer encoder. In its preference-training stage, freezing the answer encoder stopped targets drifting, and an InfoNCE term stopped the predictor collapsing to a constant answer. [measured]
- Other community repos, all PyTorch: [etornam45/vl-jepa](https://github.com/etornam45/vl-jepa) (2026-01-18), [jsw24000/vl-jepa-repro](https://github.com/jsw24000/vl-jepa-repro) (2026-05-29), [arnonbruno/vl-jepa](https://github.com/arnonbruno/vl-jepa) (says its conditional predictor has no COCO-trained result). No JAX version found.
- [arXiv 2607.23531](https://arxiv.org/abs/2607.23531) (2026-07-26, "The JEPA Paradox in Language"): squared-error latent prediction on masked text collapsed, repeated over five data seeds, because many completions are valid and the average is none of them. Cards with exactly one answer avoid most of this. Cards with several valid wordings do not.
- Suggested first set-up: frozen teacher, fixed answer wording, InfoNCE as baseline, MSE + SIGReg as the comparison. In InfoNCE, mask duplicate answers in the batch: with few distinct cards, many "negatives" are the same answer.

### 10. Many small models on one GPU

| Source | Measured | Setup |
|---|---|---|
| [JaxMARL, arXiv 2311.10090](https://arxiv.org/abs/2311.10090) | 1,024 QMIX training runs in 198.4 s | One GPU; environment and model both on the device |
| [Whitney blog, 2021](https://willwhitney.com/parallel-training-jax.html) | 100 small networks take the same time as 1, about 1 s per run | Titan X; toy MLP |
| [Fit-a-NeF, arXiv 2312.10531](https://arxiv.org/abs/2312.10531) | 17 s vs 3 h for one network at a time; gain shrinks as networks grow | A100; networks up to about 30k parameters |
| [Fast PBRL, arXiv 2206.08888](https://arxiv.org/abs/2206.08888) | At least 4x over sequential PyTorch for populations above 15 | Several accelerators; includes a compile gain |

- None gives steps per second for small transformers on a 3090, and none isolates the gain from scanning over optimiser steps. Baselines such as "one network at a time" inflate the ratios.
- Libraries: [TurbaNet](https://github.com/EthanSchmitt7/TurbaNet) (MIT, PyPI 0.3.1, 2025-04-13, Flax Linen), [fit-a-nef](https://github.com/samuelepapa/fit-a-nef) (MIT, last push 2024-01-22, depends on torch), [PureJaxRL](https://github.com/luchris429/purejaxrl) (Apache-2.0, last push 2024-09-09, the reference pattern for jit(vmap(train)) with scan inside). None is worth adopting as a dependency.
- Changes in JAX 0.12.2 that touch this pattern: donated buffers are now always marked deleted, and differentiating `lax.scan` no longer stacks copies of loop-invariant values ([changelog](https://github.com/jax-ml/jax/blob/main/CHANGELOG.md)).
- Known trap: since 0.12.1, equal arrays built separately inside a jitted function are no longer merged, so work done on them runs twice ([issue 43668](https://github.com/jax-ml/jax/issues/43668), open). Build lookup tables such as glyphs or card templates once, outside the step.

## (b) Other findings, by topic

### Image tokenizers and one vocabulary for text and image

- [google-research/fsq](https://github.com/google-research/google-research/tree/master/fsq): official FSQ notebook, plain JAX, Apache-2.0 [code read]. Trader's `fsq_core.py` already covers this and adds a reachability test.
- [kvfrans/jax-vqvae-vqgan](https://github.com/kvfrans/jax-vqvae-vqgan): Flax, Apache-2.0, last commit 2024-06-06. VQ, KL and FSQ for 256x256 ImageNet; FSQ reaches FID 7.29 vs about 7.5 in the paper [measured, TPU]. Its FSQ accepts only odd level counts, the same count in every dimension [code read].
- [google-research/maskgit](https://github.com/google-research/maskgit): JAX, archived, last push 2022-11-18.
- [avikds/multimodal-autoregressive-image-generator-from-scratch-in-jax](https://github.com/avikds/multimodal-autoregressive-image-generator-from-scratch-in-jax): 2026-09-01, no licence, one 1,201-line file. **The closest JAX match to the mouth**: 8x8 toy images labelled "left"/"right", VQ-VAE, text ids then image ids shifted by an offset into one vocabulary, one transformer, guided sampling [code read in part]. It is an exercise: 16 images, VQ loss 2.92 to 2.00. Read it for the sequence layout only.
- [SupraLabs/Supra-A2A-Nano-Exp](https://huggingface.co/SupraLabs/Supra-A2A-Nano-Exp): 29.7M parameters, Apache-2.0, 2026-06-21. One vocabulary of 50,520 = GPT-2-style text plus 256 image codes ([article](https://rits.shanghai.nyu.edu/ai/supralabs-ships-a-30m-parameter-any-to-any-model/), secondary source). Framework not verified.
- [Flax multimodal LLM tutorial](https://github.com/google/flax/blob/main/docs_nnx/examples/multimodal_llm.md): merged 2026-10-21. Image patches in, text out, MNIST captions. No image output.
- [instadeepai/stix](https://github.com/instadeepai/stix): Apache-2.0, `stix-ml` 0.1.1, 2026-09-11. Flow and discrete diffusion over mixed continuous and discrete data. A later alternative to autoregressive image codes.
- LFQ in JAX: no maintained small implementation found.

### JEPA repos in JAX newer than jepax

- le-wm-jax (2026-11-26): inference and CEM planning, cost error against PyTorch between 7e-6 and 1.2e-4 on four tasks [measured by the author on CPU and TPU; GPU not mentioned]. No training script seen in the file list.
- tinycraft-jepa (2026-10-13): complete LeWM training, probing and planning in Flax NNX, 17.9M parameters, 10 minutes on an A100. Learning rate 1e-3 beat the paper's 5e-5 at that budget. Pins jax 0.10.1.
- [ecntu/min-lewm](https://github.com/ecntu/min-lewm) (2026-08-27, NNX, no licence): minimal LeWM. Code not read.
- [AshishKumar4/dew](https://github.com/AshishKumar4/dew) (MIT, 2026-12-21): I-JEPA and V-JEPA objectives, SmolLM2 and Qwen3 loading, Grain, Orbax. Requires its own builds of JAX, jaxlib and Flax from its own package index. Read, do not install.
- [ckgresla/representax](https://github.com/ckgresla/representax) (MIT, 0.0.2, 2026-10-07): Equinox contrastive and embedding losses, including cached negatives. Alpha.
- jepax: no commits since 2026-05-05. LeJEPA is reachable only through its EB-JEPA path; open issues include mapping torch weights (23) and a full I-JEPA-H run (11).

### Text encoders and small LMs

| Model | Params | Licence | JAX path |
|---|---|---|---|
| SmolLM2-135M | 134.5M | Apache-2.0 | eqx-zoo; [jaxotron](https://github.com/rishiraj/jaxotron) (Equinox, Apache-2.0, 2026-10-20) |
| Qwen3-0.6B | 751.6M | Apache-2.0 | eqx-zoo, jaxotron, [bonsai](https://github.com/jax-ml/bonsai) (NNX, 2026-05-29) |
| Qwen3.5-0.8B | 873.4M | Apache-2.0 | eqx-zoo, language part only |
| gemma-3-270m | 268.1M | Gemma, gated | eqx-zoo |
| [nanowhale-100m](https://huggingface.co/HuggingFaceTB/nanowhale-100m-base) (2026-04-24) | 110.4M | Apache-2.0 | none found; unusual architecture |
| all-MiniLM-L6-v2 | 22.7M | Apache-2.0 | eqx-zoo |
| bge-small-en-v1.5 | 33.4M | MIT | eqx-zoo |
| Qwen3-Embedding-0.6B | 595.8M | Apache-2.0 | eqx-zoo |
| embeddinggemma-300m | 302.9M | Gemma, gated | EasyDeL has related code; not verified |
| EmbeddingGemma 2 | 744.4M | Apache-2.0 | meristax |

Parameter counts, dates and licences are from the Hugging Face API. Level 1 needs none of these inside training: a small vocabulary and a mouth trained from scratch are enough.

### Training utilities

| Tool | Version, date | Last 6 months, and note |
|---|---|---|
| jax | 0.12.2, 2026-12-21 | GPU memory pool can now grow past the 75% preallocated (0.12.1); scipy no longer a required dependency (0.12.2) |
| equinox | 0.13.8, 2026-05-05 | No release in 6 months |
| optax | 0.2.9, 2026-11-11 | Muon memory fix. EMA of parameters: `optax.incremental_update` |
| flax | 0.12.12, 2026-10-27 | RoPE added, multimodal tutorial |
| grain | 0.2.19, 2026-11-13 | Hugging Face streaming wrapper. Not needed while cards are generated on the device |
| orbax-checkpoint | 0.12.13, 2026-11-30 | Steps are kept when an async save fails (0.12.10). For small Equinox models `eqx.tree_serialise_leaves` is simpler |
| dm-pix | 0.5.0, 2026-11-05 | Channel-axis fixes for flips, blur and HSL |
| augmax | 0.4.1, 2025-05-16 | No release in 19 months |
| mixed_precision_for_JAX (MPX) | 0.1.8, 2025-07-14 | Last push 2025-11-02 |
| jmp | 0.0.4, 2023-01-30 | Unmaintained |
| xprof | 2.24.4, 2026-12-17 | Current JAX profiler front end |

For tiny models start in fp32 without remat. No mixed-precision library is needed yet.

### Speed, JAX vs PyTorch (low priority)

- [kvark/inferena, SmolLM2-135M](https://github.com/kvark/inferena/blob/main/models/SmolLM2-135M.md), RTX 5080, regenerated 2026-12-10, 128 tokens, median of 20: training step PyTorch 2.13 7.1 ms, JAX 0.11.0 11 ms; forward pass 2.5 ms vs 2.1 ms. [measured; the author also develops a competing engine]
- [JKSPL/qwen3-jax-vs-pytorch-benchmark](https://github.com/JKSPL/qwen3-jax-vs-pytorch-benchmark) (2026-09-04), 8x L40S: JAX +1.5% with fp32 gradient communication, PyTorch +5.8% with bf16. The author says the published code is not an exact reproduction of the measured model.
- No small-ViT comparison on a 3090, 4090 or 5090 was found.

### Ampere problems

- See finding 1 for the CUDA 12 cut-off.
- cuDNN attention with donated inputs crashed on one set-up ([issue 42820](https://github.com/jax-ml/jax/issues/42820), closed 2026-12-17). A later comment says a newer driver passes and suspects the old driver (550.67). Use the default attention implementation.
- On GPU, float32 matmuls may run as TF32. Use `jax_default_matmul_precision=highest` for parity checks.
- Memory: when no fraction is set, JAX preallocates 75% and can grow. Set `XLA_CLIENT_MEM_FRACTION` if other processes share the card ([docs](https://github.com/jax-ml/jax/blob/main/docs/gpu_memory_allocation.rst)).
- No open Ampere autotune crash was found in issues created since 2026-06-01. The search used eight keyword queries, so this is weak evidence of absence.

### Planning (low priority)

- [mctx](https://pypi.org/project/mctx/) 0.0.71, 2026-06-15: maintained. le-wm-jax has a CEM planner in Equinox.
- PyTorch: [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) (MIT, 2026-05-22), [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) (MIT, 2026-03-23), [facebookresearch/jepa-wms](https://github.com/facebookresearch/jepa-wms) (2026-04-11).
- INTACT ([arXiv 2607.26056](https://arxiv.org/abs/2607.26056)): no code link found in the paper.

## (c) Corrections to existing notes and ideas

| Where | Says | Found |
|---|---|---|
| `2026-12-21_jepax-smoke.md` | Environment uses `jax-cuda12-plugin` | Works for 0.12.2; the next release will raise an error on the 3090 |
| `2026-12-21_framework-measurements.md` | Lists four JAX JEPA repos | At least five more, see (a)3 and (b) |
| `2026-12-21_framework-measurements.md` | JAX vs torch.compile gap roughly 0-20% | One RTX 5080 training step shows JAX about 55% slower; one benchmark, small batch |
| `ideas/04-inner-world.md` | Reuse jepax's SIGReg loss | Fine, but convert the weight: it lacks the batch-size factor |
| `ideas/04-inner-world.md` | embeddinggemma-300m, Gemma licence, access by request | EmbeddingGemma 2 is Apache-2.0, not gated, and takes images |
| `ideas/06-ladder.md` | "The images have to pull them apart" | Not automatic: in 2611.05565 text embeddings stayed at 0.79-0.998 cosine after training with images. In the toy setting of 2601.12809 it worked |
| `ideas/06-ladder.md` | "Thinking steps" test: run 1, 2, 4 steps | Necessary but not sufficient; add the state swap and much longer runs |

## (d) Searched, not found

- Official VL-JEPA code, or any JAX version of it.
- A left/right or relational minimal-pair benchmark for general text embedding models.
- Throughput for vmapped small transformers on a 3090 or similar card.
- A tested, licensed JAX model that generates both text and image tokens at this scale.
- A licensed JAX TRM with published results.
- JAX code for V-JEPA 2-AC or INTACT.

## (e) Not done

- No code was run, no weights downloaded, no embeddings computed.
- Read only in part: the papers above (abstract, setup and the cited results, not every appendix).
- Code not read: JAX-TRM (pshdrugdiscoveryai), jackopenn/jax-trm, min-lewm, representax losses, eqx-zoo internals, meristax internals, dew.
- The full XLA issue tracker and cuDNN release notes were not reviewed for Ampere.
- Orbax with Equinox models was not checked.
- GitHub code search is limited to indexed public repos and the first page of results, so small repos may be missing.
