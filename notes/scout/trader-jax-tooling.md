# Trader JAX tooling scout

Date: 2026-12-21. Source: `Trader` (written `T/` below), HEAD 71e647b, read-only. Target: `jepa-play`, `ideas/06-ladder.md`.

Labels used here:
- **Recorded**: a result written in `T/lore`, `T/experiments/LEDGER.md` or `T/runs/*/result.md`.
- **From reading**: my conclusion from the source. Not executed.
- **CPU check**: run in the jepa-play venv on CPU (see section 8).

**Main gap.** The first need on the list, many tiny models at once on one GPU, is not in Trader. Grep of `mcts_trader`, `diff_teacher`, `tools`, `experiments` and the train scripts found no vmap over params, seeds or configs, no `lax.scan` over optimiser steps, no `optax.MultiSteps`, no `apply_if_finite`, no adaptive halting and no EMA target. A sketch that fills the gap is in (b)2.

## (a) Items by value

| # | Item | Path and lines | Verdict | Coupling |
|---|---|---|---|---|
| 1 | Scan with truncated gradient, remat body, optional bf16 carry | `T/mcts_trader/jax_agent/titans_memory.py:203-294, 432-464` | adapt | rewrite the body, copy the pattern |
| 1b | Thinking-step structure: input re-injected each step, residual update | `T/mcts_trader/jax_agent/trm_flax.py:122-193` | adapt | rewrite (Flax, unrolled, unshared weights) |
| 2 | Card generation on the GPU inside jit | `T/mcts_trader/data/synthetic_gpu.py:425-443` | adapt | pattern as-is, contents are price series |
| 3 | Cached teacher targets: manifest, schema check, masked loss | `T/mcts_trader/data/segment_pool.py:838-877, 924-945`; `T/train_phase2.py:1750-1787` | adapt | thin adapter |
| 4 | Freezing by `multi_transform` + `set_to_zero` | `T/train_phase2.py:317-326, 1177-1206` | take | as-is |
| 4b | Collapse gauge: predicted and target latent std in the step metrics | `T/train_phase2.py:379-386` | take | as-is |
| 4c | Parameter fingerprint, refusal when a restore loaded nothing | `T/mcts_trader/jax_agent/checkpoint_io.py:723-747, 896-912` | take | thin adapter |
| 5 | FSQ quantiser, code reachability test, usage-entropy loss | `T/tools/candle_lang/fsq_core.py:30-142`; `l4_model.py:162-224` | take | small port: `FSQ` is a Flax `nn.Module` |
| 6 | Gradient stop between core and heads | `T/mcts_trader/jax_agent/muzero_model.py:950` | take | as-is |
| 7 | Per-step delta norm and cosine diagnostics | `T/mcts_trader/jax_agent/cycle_balance.py:220-266` | adapt | thin adapter |
| 8 | Persistent compile cache | `T/train_jax_fast.py:15-39` | adapt | as-is minus two env lines |
| 9 | Traced loss weight, so annealing does not recompile | `T/tools/candle_lang/train_l4.py:374-396` | take | as-is |
| 10 | Replay on the device: preallocated arrays, recent/uniform mix, vmap gather | `T/mcts_trader/jax_agent/replay_buffer.py:10-13, 303-363, 417-419` | adapt | rewrite |
| 11 | Difficulty controller: EMA, dead band, patience | `T/diff_teacher/regret_curriculum.py:96-148` | adapt | thin adapter |
| 12 | Clipping with a stopped gradient on the scale | `T/mcts_trader/jax_agent/titans_memory.py:297-314` | take when there is an inner gradient | as-is |
| 13 | Zero-init projection for modules added later | `T/mcts_trader/jax_agent/trm_encoder_v3.py:9-29, 146-173` | take | rewrite in Equinox |
| 14 | Store indices, rebuild observations later | `T/mcts_trader/training/self_play.py:638-754, 721-722, 937-986` | adapt: store card seed + level | rewrite |
| 15 | Linear CKA | `T/tools/orchestration/divergence_metrics.py:262-290` | take | as-is |
| 16 | Small token transformer with bigram and shuffled controls | `T/tools/candle_lang/token_lm.py:262-560` | adapt for the text mouth | thin adapter |
| 17 | Loop rollback on a rolling metric | `T/mcts_trader/training/safe_checkpoint.py:602-978` | skip, write fresh | see (c) |
| 18 | Prioritised replay (sum tree) | `T/mcts_trader/jax_agent/expert_buffer.py:347-413, 656-712` | skip | numpy loops |
| 19 | mctx search | `T/mcts_trader/jax_agent/mctx_search.py:65-140, 196-303` | later | thin adapter |

## (b) Top 5, how to lift each

### 1. Thinking loop with scan, truncation and remat

What the old TRM does (`trm_flax.py:51-220`): two Python loops, H_cycles x L_cycles (4 x 6 in `muzero_model.py:354-355`). The inner step is `latent = latent + mlp(concat([state, latent]))`; after each H cycle, `output = output + mlp(concat([latent, output]))`.

- It has **no gradient truncation, no halting, no deep supervision and no scan**.
- `share_weights` exists (66, 74-84, 143) but defaults to False and no caller sets it. The trained models are therefore H*L separate MLPs, and cannot be run for more steps than they were trained with. The "1, 2, 4 steps" test needs shared weights.
- Halting appears only as an optional sketch in `T/lore/research/TRM+MCTS Agent.md:219` (grep line seen, file not read).

The scan pattern to copy is in `titans_memory.py`:
```python
M_params = jax.tree_util.tree_map(
    lambda x: jax.lax.stop_gradient(x).astype(jnp.float32), M_params)
...
new_M = tuple(M_i.astype(jnp.bfloat16) for M_i in new_M)
body = jax.checkpoint(body)
(_, _), ys = jax.lax.scan(body, (M_init_b, S_init_b), inputs)
```
That truncates every step. For thinking steps, truncate only before the last k:
```python
def body(z, i):
    z = jnp.where(i == n - k, jax.lax.stop_gradient(z), z)
    z = z + cell(jnp.concatenate([z, x]))   # same cell each step
    return z, z
zT, zs = jax.lax.scan(jax.checkpoint(body), z0, jnp.arange(n))
```
Return `zs` and score steps 1, 2 and 4 from one compiled function with n = max. Start halting as a readout: record the first step where the change in z falls below a threshold. That gives data before any halting loss is written.

Evidence:
- **Recorded**: grad_norm was inf on every step and `optax.zero_nans()` hid it; stopping the gradient on the carry brought it to 3.7-70 (`T/lore/notes_2026-05-16.md:89-109`).
- **Recorded**: fp32 at batch 256 asked for 42.66 GB, batch 128 for 21.33 GB; with the bf16 carry it used about 11.9 GB and finished 3 seeds (`T/runs/749_titans_mag/result.md`).
- **Recorded, null**: the Titans module itself did not help. First verdict -3.11pp; re-scored with the corrected test it is -0.33pp (`T/lore/notes_2026-05-20.md:17`). Take the scan pattern, not the module.

Check first: whether a tiny model needs remat or bf16 at all. Both exist for memory; start in fp32 without remat. Log the grad norm before clipping.

### 2. Cards generated inside the training step

```python
@partial(jax.jit, static_argnames=('n_envs', 'level', 'n_assets', 'n_steps'))
def generate_synthetic_on_device(key, n_envs, level, n_assets, n_steps, noise_level):
    keys = jax.random.split(key, n_envs)
    return jax.vmap(
        lambda k: _generate_single(k, level, n_assets, n_steps, noise_level)
    )(keys)
```
**Recorded** (`T/lore/notes_2026-02-23.md:438-460`): 262 ms to 3.4 ms per episode; buffer refill 2145 ms to 30 ms, 70x. The CPU version used Python loops and a PCIe Gen1 x4 link, so do not expect the same ratio.

Change on lifting: `level` is static, so each level is a separate compile and a batch holds one level. Make it an array and use `jax.lax.switch` or data-driven recipe fields. Under vmap a switch with a batched index evaluates every branch, so keep branches cheap.

New code that joins this with many models and many steps:
```python
@partial(jax.jit, donate_argnums=(0, 1))
def many(params, opt, keys):                    # leading axis = seed
    def step(c, _):
        p, o, k = c
        ks = jax.vmap(jax.random.split)(k)
        p, o, loss = jax.vmap(one_step)(p, o, ks[:, 0])  # one_step makes its own cards
        return (p, o, ks[:, 1]), loss
    (p, o, k), losses = jax.lax.scan(step, (params, opt, keys), None, length=K)
    return p, o, k, losses
```
Setup: `eqx.filter_vmap(Model)(keys)`, then `eqx.partition(models, eqx.is_inexact_array)`, then `jax.vmap(tx.init)(params)`. **CPU check**: this shape ran with 4 seeds, 10 steps per call, 3 mixed levels; one compile for two calls; donated buffers were freed. GPU speed not measured.

Check first: steps/s for 1, 8, 32 and 128 seeds on the 3090. Configs that change shapes (width, depth) cannot share a vmap; learning rate, loss weights and level mix can, if passed as arrays.

### 3. Cached teacher embeddings with a manifest

`segment_pool.py` keys shards by tag + content hash and checks schema version and dimensions. Missing rows are NaN, and the loss masks them:
```python
valid = jnp.isfinite(tgt_bella)
tgt_safe = jnp.where(valid, tgt_bella, 0.0)
sq = (pred_bella - tgt_safe) ** 2
... jnp.sum(sq * valid_f, ...) / jnp.maximum(jnp.sum(valid_f, ...), 1.0)
bella_valid_frac = jnp.mean(valid_f)
```
Copy the `where` before the subtraction: masking after it would leave NaN in the gradient. Change one thing: raise when a shard is missing or the valid fraction is 0. In Trader that case gives a loss of 0 and training goes on.

Evidence:
- **Recorded, null after correction**: run 740 (teacher predictions as an auxiliary head, weight 0.1) first read -1.92pp, corrected to -0.69pp; its valid fraction was never verified. Run 757 (14-number teacher summary) first read -5.80pp, corrected to -0.52pp (`T/lore/notes_2026-07-05.md:102-113`). The `result.md` files of both still show the old numbers.
- **Recorded**: a stronger teacher (+8.118) gave a worse student (median +0.6923 against +0.9914), 0 of 3 (`T/experiments/LEDGER.md:96`).
- These were trading targets. They do not test embedding distillation, but they are no support for it either.
- **Recorded**: old shards had mismatched columns and were recomputed (comment at `segment_pool.py:838-840`).

Check first: teacher id, pooling, dtype and text hash in the manifest; then a probe on the raw teacher embeddings, to confirm they separate the card answers before a student is trained on them.

### 4. Safety set

a) **Freezing.** Copy `train_phase2.py:317-326`. `optax.masked(inner, mask)` returns the raw gradient as the update where the mask is False. **Recorded**: encoder grad_norm 383 at step 0, latent std 4.2 to 2600+ (`T/lore/notes_2026-04-03.md:34-36`). **CPU check**: optax 0.2.9 still does this (a frozen leaf with gradient 5 received update +5).

b) **Collapse gauge.** Copy `train_phase2.py:379-386`: `jnp.std(pred_latent)` and `jnp.std(latent_t1)`. **Recorded** use: 1.06/4.26 moved to 4.03/4.19 while consistency loss fell 13.23 to 1.28 (`T/lore/notes_2026-04-01.md:89-116`). Compute std per dimension over the batch, then report mean and minimum: a global std can stay high when all rows are equal.

c) **NaN guard.** Trader checks every 50 iterations and raises (`trainer.py:1570-1579, 1676-1682`). With vmapped seeds one bad seed must not stop the rest, so use `optax.apply_if_finite` inside the vmapped step and log its counters. Do not use `optax.zero_nans` alone; it hid the inf gradients in item 1.

d) **Restore check.** Copy `param_fingerprint`; for Equinox pass `eqx.filter(model, eqx.is_array)`. **Recorded in code** (`checkpoint_io.py:905-912`): flax returned its `target` object unchanged when nothing was found, so a run continued on random weights. Equinox deserialisation has no such path, but the fingerprint still proves which weights an evaluation used.

e) **Gradient stop.** `muzero_model.py:950` calls `prediction(stop_gradient(next_latent_state))`. This is the "no mouth-to-core gradient" rule. Test it: the gradient of the mouth loss with respect to core params must be exactly 0.

### 5. FSQ for the image mouth

Copy `FSQ`, `level_centers` and `assert_all_codes_reachable` from `fsq_core.py:30-142`, and `entropy_loss` from `l4_model.py:162-224`. They have no market code; `l4_model.py` uses one constant, `C.DIV_EPS`. **Correction after review:** `FSQ` is a Flax `nn.Module`, and Flax is not in the new venv. It has no trainable parameters, so port it to plain functions or an Equinox module; `assert_all_codes_reachable` calls `fsq.init`/`fsq.apply` and needs the same change. Do not copy `T/tools/tokenizer_c0/fsq.py`: it lacks the even-level shift, so one code per even level cannot be reached.

Evidence (all **recorded**):
- Without the entropy loss: 172 of 12800 codes used (1.3%); with a 256 grid, 75 of 256 (`T/runs/796_token_v2/L4_RESULT.md`).
- Entropy loss + strided pooling: transfer 23/150 to 89/150, usage 63-74% (`T/lore/notes_2026-06-06.md:335-347`).
- Entropy loss with **mean** pooling was worse (34 of 256). Both changes are needed (`T/lore/handoff_2026-06-06_signal-processing-panel.md:28-30`).
- Higher usage did not mean higher transfer: 63% usage gave 89, 74% gave 40. Do not tune on usage.
- The tokens gave no useful trading prediction (+0.0003, `T/runs/789_token_c0/RESULT.md`).

Check first: whether the first image mouth needs a codebook at all. For small rendered cards, direct pixel or cell classification is simpler.

## Brief items in order

### 1. Speed and compile

- **Autotune level 4: no measured benefit recorded, and no autotune crash recorded.** Grep of `T/lore` for "autotune" gave no hits. The flags are at `train_jax_fast.py:21` and `train_phase2.py:33-40`. That assignment overwrites any `XLA_FLAGS` the user set. Leave the flag out until timed.
- **Cache.** Trader sets `jax_compilation_cache_dir`, `jax_persistent_cache_min_entry_size_bytes=-1` and `jax_persistent_cache_min_compile_time_secs=0`. All three names exist in 0.12.2. JAX 0.12.2 places the per-fusion autotune cache under the compile cache by itself (`jax/_src/compiler.py:355-364`), so the XLA cache flag is not needed.
- **Allocator.** `TF_GPU_ALLOCATOR=cuda_malloc_async` is still set at `train_jax_fast.py:22`. **Recorded**: `CUDA_ERROR_ILLEGAL_ADDRESS` was attributed to it; removing it and preallocating 85% ran past epoch 144 (`T/lore/notes_2026-04-04.md:13-22`). Do not copy that line.
- **Shapes.** `path_solver.py:76` pads inside the jitted function. **CPU check**: a new input length still retraces. Pad before the call.
- **Batching.** Sequential rollouts replaced by a fixed padded batch + scan `unroll=2`: 509 s to 169 s per epoch, **recorded** (`T/lore/notes_2026-02-27.md`). The code with `unroll=` was not located in the current tree.
- **Less work.** Precompute, lower frequency and dropping a tiled axis: 144 s to about 6 s per epoch, **recorded** (`T/lore/notes_2026-02-02.md`).
- **bf16.** No measured speedup found. It was once off for inf/nan in the loss (`T/lore/PRECISION_AND_PERFORMANCE.md:23-30`).

### 2. Train step

- `trainer.py:351-360, 1461-1512`: clip by global norm, adamw with a schedule, one jitted step, no buffer donation, no accumulation.
- `train_l4.py:396` donates only the batch. Its comment at 21-22 says donating params would corrupt training. That is wrong if the caller rebinds the returned state, as the sketch in (b)2 does.
- Metrics stay on the device and are converted once at the end (`trainer.py:1670-1716`). Keep this; `token_lm.py` and `train_l4.py` block on every step.

### 3. Problems hit

| Lesson | Where |
|---|---|
| `optax.masked` passes raw gradients for frozen leaves | `T/lore/notes_2026-04-03.md:34-36` |
| `zero_nans` hid an inf gradient on every step | `T/lore/notes_2026-05-16.md:89-109` |
| A -1e9 mask followed by a mean made targets uniform in float32; exclude masked entries | `T/lore/notes_2026-05-23.md:34` |
| Host-to-GPU transfers racing the step aborted the run; fence with `block_until_ready` | `T/lore/notes_2026-04-04.md:13` |
| JAX calls from a background thread crashed; numpy only in threads | `T/lore/notes_2026-04-04.md:20`; fix in `train_phase2.py:562-657` |
| A hang blamed on recompiles was a non-reentrant lock | `T/lore/notes_2026-02-01.md:115-290` |
| Slicing the full range per slot moved 170 MB per step: 5617 s against 41 s per epoch | `T/lore/notes_2026-04-12.md:19-52` |
| LR `decay_steps` 5x too long, so cosine never decayed | `T/lore/notes_2026-02-16.md:166` |
| A value target taken from the model's own output gave loss 0, then divergence | `T/lore/notes_2026-04-03.md:52-58` |
| Cached arrays captured by a jitted function went stale; pass data as arguments | `T/train_jax_fast.py:1170-1183` |
| An 11.6 GiB encoder call was fixed by chunking with `lax.map` + `jax.checkpoint` (difference 2.2e-05) | `T/lore/handoff_2026-05-30_786-oom-fix-tmux-orchestration.md:21-26`; code not located |
| Unresolved stall inside XLA after checkpoint saves; mitigation was a log-staleness watchdog | `T/lore/notes_2026-07-12.md:3-25` |

`lax.map` in 0.12.2 has a `batch_size` argument, so the chunking needs no custom code.

### 4. SSL pieces and diff_teacher

- **Latent consistency** is at `trainer.py:1002-1046`, weight 0.5 at 1147-1152 (the brief pointed to `trainer_losses.py`). Target = same params with `stop_gradient`, MSE, no EMA, no projector.
- **SSM scan** (`diff_teacher/mamba/ssm.py:143-164`): sequential `lax.scan` is the default; `associative_scan` is optional and noted at 18 GB or more. No custom kernel. Per-layer `nn.remat` at `mamba_flow.py:120-145, 307-308`; about 50% less peak memory is claimed in `T/diff_teacher/CLAUDE.md`, not measured.
- **diff_teacher throughput**: no training throughput record found in lore.
- **minGRU** via `associative_scan` (`trm_encoder_v3.py:338-370`) works for gates that do not depend on the state. A thinking step does depend on it, so this does not parallelise thinking.

### 5. Replay and host/device

- `replay_buffer.py:340-345` calls `jnp.array(self._log_prices)`, copying the whole host array on each sample.
- The `.at[].set` helper (10-13) does not donate, so in-place reuse is not guaranteed.
- **Favouring wrong cards** has no working precedent. `expert_buffer.update_priorities` (697) is called only from a test, so priorities never followed the loss. Importance weights were computed but not applied for a time (`T/lore/notes_2026-01-31.md:147,186`).
- With generated cards no buffer of observations is needed. Keep (seed, level, family, EMA error) arrays on the device, sample with `jax.random.categorical(key, logits)`, and mix in a uniform share. Untested.
- `regret_curriculum.py` uses the error level. `ideas/05` asks for learning progress, so feed it the change in error. **Recorded** failure of a controller: difficulty reached 1.0 on level 0 and epochs were wasted (`T/lore/notes_2026-01-15.md:290-295`).

### 6. Search (low priority)

A learned latent model must expose `encode(obs) -> z`, `predict(z, action) -> z'`, and heads for reward, value and action prior. mctx takes `RootFnOutput(prior_logits, value, embedding)` and a `recurrent_fn(params, rng, action, embedding)` that returns `RecurrentFnOutput(reward, discount, prior_logits, value)` and the next embedding (`mctx_search.py:65-140, 196-247`). Illegal actions must also be masked inside `recurrent_fn`. **Recorded**: search with the learned model took the same weights from +0.839 to -6.92 (LEDGER 832/E5-autopsy), so test multi-step prediction before planning on it.

### 7. Checkpointing

- `trainer.save_checkpoint` (1720-1929): `flax.training.checkpoints` (orbax backend), full train state, JSON sidecars with architecture and fingerprint. `overwrite=True` deleted newer checkpoints on resume, so the default is now False. A save behind the newest step can succeed and then be pruned at once, so the code verifies the path on disk.
- `train_phase2.save_checkpoint` (1977-1999): pickle, no optimiser state, no RNG key; an exact resume is not possible.
- Restore to another shape: not supported as a resize. New heads are zero-initialised and shapes compared (`checkpoint_io.py:708-720`).
- New project: `eqx.tree_serialise_leaves((params, opt_state, key, step))`, written to a temp file and renamed. For vmapped models, save the stacked tree and slice one seed on load.

### 8. Versions

| Package | Trader env | jepa-play |
|---|---|---|
| python | 3.10 | 3.12 |
| jax | 0.6.2 | 0.12.2 |
| optax | 0.2.6 | 0.2.9 |
| flax / orbax / mctx | 0.10.7 / 0.11.30 / 0.0.5 | not installed |
| chex | 0.1.90 | 0.1.92 |
| numpy | 1.26.4 | 2.5.5 |
| equinox | none | 0.13.8 |

**CPU check** results in the new venv:

| API | Status |
|---|---|
| `jax.device_put_sharded` (`T/tools/candle_lang/shard.py:44`) | **missing**; use `jax.device_put` with a sharding |
| `jax.tree_map` | **missing**; `jax.tree.map` and `jax.tree_util.tree_map` exist |
| `XLA_PYTHON_CLIENT_MEM_FRACTION` | works, deprecated; use `XLA_CLIENT_MEM_FRACTION`. Setting both raises (`jaxlib/xla_client.py:180-190`) |
| `jax.random.PRNGKey` | exists; `jax.random.key` is the newer form |
| `lax.scan, map, switch, while_loop, associative_scan, stop_gradient`, `jax.checkpoint`, `jax.clear_caches`, `jax.block_until_ready` | exist |
| `tree_util.tree_flatten_with_path, keystr` | exist |
| optax `multi_transform, set_to_zero, masked, zero_nans, apply_if_finite, MultiSteps, partition, warmup_cosine_decay_schedule, huber_loss, global_norm` | exist |
| equinox `filter_vmap, filter_jit, partition, combine, filter_checkpoint, tree_serialise_leaves, internal.while_loop` | exist |
| strings `xla_gpu_autotune_level`, `TF_GPU_ALLOCATOR` | present in the CUDA plugin binary; effect not tested |
| flax, orbax, mctx APIs | not checked, not installed. Equivalents: `eqx.Module`, `eqx.filter_checkpoint` for `nn.remat`, `eqx.tree_serialise_leaves` for orbax; none for mctx |

Pins: `optax==0.2.6` in `requirements.txt` exists because `rebuild_optimizer_state` uses a semi-private API; do not carry that function over. numpy 1.26.4 is frozen in the old env and the new venv has 2.5.5; code copied from Trader has not been tested on numpy 2.

Checks were attribute lookups plus one small CPU script in the scratch folder: a toy 20-step fit of the (b)2 sketch, the `optax.masked` comparison and the retrace count. That goes slightly past the one-line checks the brief describes. No Trader code was imported and the GPU was not used.

### 9. Other tools

| File | Lines | Use |
|---|---|---|
| `tools/profile_memory.py` | 328 | imports torch, arithmetic estimates; skip |
| `tools/profile_training.py` | 322 | imports torch, polls nvidia-smi; skip |
| `tools/benchmark_parallelization.py` | 304 | search-specific; skip |
| `tools/benchmarks/profile_bottleneck.py` | 162 | search-specific, hardcoded path; skip |
| `tools/benchmarks/profile_mcts_detailed.py` | 196 | same; skip |
| `tools/benchmarks/measure_pci_bandwidth.py` | 54 | host/device bandwidth, no coupling; take if needed |
| `tools/benchmarks/measure_vram_bandwidth.py` | 52 | not read |
| `tools/benchmarks/task768_bit_identity_check.py` | 694 | idea only: compare old and new code on random inputs |
| `tools/benchmarks/task768_*` (4 others), `test_titans*.py` (2) | 622, 195 | not read |

`safe_run.sh`, run records and the queue are covered in `notes/2026-12-21_trader-tooling-scout.md`.

## (c) Skip, and why

**Recorded as not helping**
- Titans memory module: no effect (run 749; first read -3.11pp, corrected to -0.33pp).
- Entropy regularisation run 763: null, best +0.55pp.
- Teacher auxiliary heads: no effect (runs 740 and 757; first read as clear losses, both corrected to null).
- Value distillation: failed 3 of 3 (LEDGER 857; the numbers of 860 are marked void).
- Mixing 25% uniform into self-distillation targets: reduced collapse (hold about 91% against 99%) but cost return (LEDGER 885/887). Relevant to the reward-loop guard in `ideas/05`: the collapse came from the self-distillation loop.
- Temporal ATC: listed under dead ends, "do NOT retry" (`T/lore/notes_2026-04-22.md:99`). No A/B numbers found.

**Broken or never active (from reading)**
- `trainer_losses.py`: uses `optax` and `traverse_util` without importing them (101, 120, 137-146, 175, 208), so per-head clipping would raise NameError.
- `atc.py:226-231`: looks for `hidden_state`, but the model returns `latent_state`, so it falls back to value logits.
- `redo.py`: the caller waits for `latent_states` (`train_jax_fast.py:1590`), which self-play never emits (`self_play.py:889-910`); `reset_optimizer_for_recycled` does nothing.
- `safe_checkpoint.py`: rollback does not reset its metric history or patience counter (907-937), so it can fire again next epoch, and it does not change the RNG. Off by default; no recorded benefit. A fresh version should reset both, change the key and lower the learning rate.
- `expert_buffer.py`: priorities never updated in production; Python loops per sample.

**No recorded result**
- Cycle-balance losses (`cycle_balance.py:31-169`): only an "Expected Effect" is written. Keep the diagnostics.
- PopArt (`popart.py`): for changing reward scales. `update_statistics` branches on `state.count == 0` in Python, so it cannot be traced as written.
- `schedules.py`: a wrapper around optax schedules. Call optax directly.

## (d) Files read

`T/mcts_trader/jax_agent/`
- Full: `trm_flax.py`, `titans_memory.py`, `cycle_balance.py`, `trm_encoder_v3.py`, `trainer_losses.py`, `atc.py`, `redo.py`, `replay_buffer.py`
- `muzero_model.py` 657-975, outline of the rest
- `trainer.py` 1-60, 335-470, 895-1180, 1240-1930, 2276-2293, outline of the rest
- `checkpoint_io.py` 1-60, 700-941
- `mctx_search.py` 25-363
- `sampled_search.py` 1-60, 330-520
- `expert_buffer.py` 100-135, 345-528, 656-716
- `path_solver.py` 36-172, 300-395
- `popart.py` 1-140
- `schedules.py` 90-212

`T/mcts_trader/` other
- `data/synthetic_gpu.py` 1-150, 385-443
- `data/segment_pool.py` 835-975
- `training/self_play.py` 584-986
- `training/safe_checkpoint.py` 594-978
- `training/adaptive_calibration.py` 1-60

`T/` root
- `train_jax_fast.py` 1-75, 1080-1190, 1570-1622, 2025-2060
- `train_phase2.py` 305-395, 562-657, 1115-1230, 1505-1515, 1735-1800, 1960-2060, 2385-2425
- `requirements.txt`; `requirements.frozen.txt` (grep)

`T/diff_teacher/`
- `CLAUDE.md`; `mamba/ssm.py` full; `regret_curriculum.py` 1-300; `generation/streaming.py` 95-135, 205-229; `mamba/mamba_flow.py` grep only

`T/tools/`
- `candle_lang/fsq_core.py` and `l4_model.py` full; `candle_lang/train_l4.py` 1-420; `candle_lang/token_lm.py` 262-560
- `orchestration/divergence_metrics.py` 255-295
- `benchmarks/measure_pci_bandwidth.py` full; `benchmarks/profile_bottleneck.py` 1-90
- First 20-40 lines only: `profile_memory.py`, `profile_training.py`, `benchmark_parallelization.py`, `benchmarks/profile_mcts_detailed.py`, `benchmarks/task768_bit_identity_check.py`

`T/lore`, `T/experiments/LEDGER.md`, `T/runs/*/result.md`: the cited line ranges and grep hits, not whole files.

**Not read**
- `diff_teacher`: `train.py`, `teacher.py`, `encoder.py`, `conv_flow_matching.py`, `flow_matching.py`, `mamba/bimamba.py`, `mamba/mamba_block.py`, and the rest not listed above
- `mcts_trader/jax_agent`: `returns.py`, `factored_search.py`, `oracle_distillation.py` (grep only), and files not listed above
- `mcts_trader/env`, `T/trader_env` beyond dist-info names
- Benchmarks marked "not read" in item 9
- Weights, data, `.env` and `config/real_trade_config.py`: not opened, by rule
