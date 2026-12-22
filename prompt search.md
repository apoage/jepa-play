# Search prompts for jepa-play

Each prompt below is self-contained: paste it as-is into a fresh session. Output goes to a file named in the prompt.

---

## A. Trader JAX tooling scout (READ-ONLY)

```
You are a read-only scout. Do not modify anything except files you create under ~/jepa-play/notes/scout/ (create that directory).
Do not use PyTorch for anything. Do not install packages. Do not run training code. Do not run any git command that changes state.

GOAL
A new repo, ~/jepa-play, will train small self-supervised vision models (JEPA / LeJEPA / I-JEPA style, ViT-Tiny 5-15M parameters,
distillation against frozen embedding models, a small language decoder on a frozen latent, simple latent-planning loops) in JAX
on ONE RTX 3090 (24 GB). Framework is JAX with Equinox or Flax NNX, recent versions (jax 0.12.x, equinox 0.13.x, optax 0.2.9,
grain 0.2.19 are what is installed in ~/jepa-play/.venv). Find what from the Trader repo's JAX training code transfers.

WHERE
/run/media/lukas/gg/Trader  (NTFS on a spinning disk, so list directory by directory, depth <= 4, never du/find the whole tree).
It is JAX/Flax (jax 0.6.2 in trader_env, python 3.10, optax==0.2.6, mctx, chex). Do NOT open: model weights or data
(*.pt *.ckpt *.safetensors *.npz *.npy *.pkl *.db *.parquet), runs/ logs beyond file names, .env, config/real_trade_config.py
(secrets: report key NAMES only, never values). Do not read ~/.hermes/kb or ~/hermes/kb.

ALREADY DONE (read first, do not repeat)
- ~/jepa-play/notes/2026-12-21_trader-tooling-scout.md : repo map and the non-JAX tooling picks (safe_run.sh, experiment SPEC/LEDGER convention,
  paired-bootstrap stats, run_queue.sh, checkpoint fingerprints).
- First grep pass (by hand): train_jax_fast.py lines 21-39 enable the persistent compilation cache (JAX_COMPILATION_CACHE_DIR,
  jax_persistent_cache_min_entry_size_bytes=-1, jax_persistent_cache_min_compile_time_secs=0) and set
  XLA_FLAGS=--xla_gpu_autotune_level=4 with --xla_gpu_per_fusion_autotune_cache_dir. No donate_argnums in train_jax_fast.py,
  mcts_trader/jax_agent/*.py or diff_teacher/*.py. Counts there: lax.scan 17, jax.vmap 16, static_argnums/names 18,
  jax.checkpoint/remat 5, associative_scan 4.

WHAT TO FIND (this is the work; read the code, do not guess from file names)
For each item give: path:line-range, what it does, the exact JAX idiom (quote at most 12 lines per item), which JAX/Flax/Optax API it uses
and whether that API is deprecated or removed in current JAX, coupling to trading (as-is / thin adapter / rewrite), and a verdict take / adapt / skip.
1. Speed and compile practice: jit with static vs traced args, lax.scan over several optimiser steps, vmap use, mixed precision (bf16),
   rematerialisation, gradient accumulation, the compilation-cache setup, XLA_FLAGS and XLA_PYTHON_CLIENT_* settings. Is autotune level 4 worth it?
   (An outside benchmark reported a JAX ViT-Base crash on H100 with autotune on; say whether Trader hit anything like it, grep lore/ for it.)
2. Train-step structure: how state is carried (TrainState / dataclass / pytree), optax chain (clipping, schedules, weight-decay masks, EMA),
   metrics returned from inside jit, NaN/inf guards, PRNGKey discipline, rollback on divergence.
3. Problems they hit and fixed: grep code and lore/ for recompil, OOM, XLA, compile time, donate, unroll, cache, preallocate;
   quote the lesson in one line each with file:line.
4. Self-supervised and representation pieces: mcts_trader/jax_agent/atc.py (temporal InfoNCE), redo.py (dormant-neuron recycling),
   trainer_losses.py around lines 1002-1152 (latent consistency loss: is there any EMA target network, stop_gradient or projection head?),
   titans_memory.py, and diff_teacher/ (302M flow-matching generator with Conv/Mamba blocks: is the scan a pure-JAX associative_scan or a custom kernel,
   what throughput did they record).
5. GPU replay and data: replay_buffer.py ring buffer (preallocated device arrays, dynamic_update_slice, sampling under jit),
   data/synthetic_gpu.py, and any host<->device transfer pitfall they documented.
6. Search and planning: mctx_search.py, sampled_search.py: how mctx is wired (root/recurrent function signatures, batch of roots),
   Gumbel MuZero, vmap over candidate actions. State the minimal interface a learned latent model must expose to plug into it,
   so a JEPA predictor could be the recurrent function in a toy simulator.
7. Checkpointing: checkpoint_io.py (orbax vs pickle vs custom), what is saved (params, opt_state, rng, step), async saving,
   restore into a different shape.
8. Versions: from requirements.txt and trader_env/lib/python3.10/site-packages/*.dist-info list jax, jaxlib, flax, optax, orbax, chex, mctx,
   numpy with versions, and say which pins are old for December 2026 and what breaks if they are upgraded to jax 0.12 / optax 0.2.9.
9. Anything else JAX-reusable not yet listed (tools/profile_*.py, tools/benchmarks/, step-time or memory measurement scripts) with line counts.

OUTPUT
Write ~/jepa-play/notes/scout/trader-jax-tooling.md with sections: (a) table of items sorted by value (path, lines, verdict, coupling),
(b) the top 5 with the concrete way to lift each (copy / adapt / rewrite) and what to check first, (c) what to skip and why,
(d) every file you actually read, with line ranges. Say "not read" for anything you did not open. Concrete paths and line numbers, no adjectives.
```

---

## B. Recent JAX training tooling and JAX-JEPA state (WEB SEARCH)

```
You are a research scout with web search. Do not use PyTorch. Do not run code. Write only ~/jepa-play/notes/scout/jax-tooling-recent.md.

CONTEXT
~/jepa-play trains small JEPA-style vision models in JAX (jax 0.12.2, equinox 0.13.8, optax 0.2.9, grain 0.2.19) on one RTX 3090 (24 GB, Ampere).
Starting codebase: github.com/sugolov/jepax (I-JEPA, JAX/Equinox, last commit 2026-05-05). Date today: 2026-12-21.
The owner wants the most recent tools, not what a 2024 blog recommends.

FIND, WITH A LINK, A DATE AND A VERSION FOR EVERY CLAIM
1. JAX-native JEPA / LeJEPA / V-JEPA / EB-JEPA implementations newer than jepax: repo, last commit date, what is reproduced, licence, tests.
   Include whether SIGReg (LeJEPA) exists in JAX and where.
2. Recent training utilities for JAX on a single consumer GPU: mixed precision (MPX or equivalent), gradient checkpointing, optax
   schedules and EMA helpers, Orbax checkpointing for Equinox models, Grain data pipelines (augmentation on CPU vs on device),
   on-device augmentation libraries (dm-pix or newer), profiling tools. For each: current version, and what changed in the last 6 months.
3. Measured speed and memory numbers for JAX vs PyTorch on RTX 3090 / 4090 / 5090 class cards for small ViTs (5-90M params) and attention blocks.
   Only measurements with code or a clear setup; mark anything that says "illustrative" or has no code as such. Include XLA flags used, jax version, and batch size.
4. Known problems on Ampere GPUs with the current JAX/XLA: autotune crashes, cuDNN or cuBLAS version issues, bf16 vs TF32 matmul precision defaults,
   memory preallocation behaviour. Link the issue or release note.
5. Recent JAX world-model and planning libraries (mctx alternatives, JAX MPC, latent-planning code for JEPA world models: LeWorldModel, INTACT, V-JEPA 2-AC).
   Which have code, which are JAX, which are PyTorch only.
6. Recent text-embedding or small-language-model options that can run in JAX on 24 GB beside a small vision model (for the 'distil JEPA against text embeddings'
   and 'language decoder on a frozen latent' experiments): model, params, JAX/Flax/Equinox port or loader status, licence.

RULES
- Prefer primary sources: repos, release notes, arXiv, official docs. Blogs only if they show code and numbers.
- If a number or claim is in a source's abstract but not in its body, say so. If you could not open a source, say "not opened".
- Give the 10 most useful findings first, then the full list. No adjectives, no marketing language.
```

---

## Notes for whoever runs these
- A needs read access to `/run/media/lukas/gg/Trader` (read-only). It does not need the network.
- B needs web search. It does not need the Trader drive.
- Neither prompt needs the GPU. Use the `orch-res run gpu` lease only if a later step trains something.
