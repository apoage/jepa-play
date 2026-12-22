# Trader JAX Tooling Scout for `~/jepa-play`

Source repo: `Trader` (read-only).
Target stack (`~/jepa-play/.venv`): Python 3.12, `jax==0.12.2`, `jaxlib==0.12.2`, `equinox==0.13.8`, `optax==0.2.9`, `grain==0.2.19`, `chex==0.1.92`, `jaxtyping==0.3.11`, `numpy==2.5.5`, 1x RTX 3090 (24 GB).
Source stack (`trader_env`): Python 3.10, `jax==0.6.2`, `jaxlib==0.6.2`, `flax==0.10.7`, `optax==0.2.6`, `orbax-checkpoint==0.11.30`, `chex==0.1.90`, `mctx==0.0.5`, `numpy==1.26.4`.

---

## (a) Items sorted by value for `~/jepa-play`

| Rank | Path | Lines | What | Coupling | Verdict |
|---:|---|---:|---|---|---|
| 1 | `tools/candle_lang/token_lm.py` + `tools/candle_lang/train_l4.py` | 476–546 / 378–444 | Single-GPU JAX train loop: pre-loop VRAM envelope, `setdefault` `MEM_FRACTION` (default `PREALLOCATE`), `donate_argnums` on batch only, `block_until_ready`, warmup-cosine AdamW, padded-tail `valid` mask | thin adapter | **take** |
| 2 | `train_jax_fast.py` + `train_phase2.py` | 15–39 / 29–40 | Persistent JAX compilation cache (`jax_compilation_cache_dir`, `min_entry_size_bytes=-1`, `min_compile_time_secs=0`) + XLA env contract (no `cuda_malloc_async`, keep `PREALLOCATE=true`) | as-is | **take** |
| 3 | `train_phase2.py` | 290–335, 1080–1206 | `optax.multi_transform` + `jax.tree_util.tree_map_with_path` + `optax.set_to_zero()` for frozen-backbone + multi-LR parameter groups | thin adapter | **take** |
| 4 | `mcts_trader/jax_agent/mctx_search.py` + `sampled_search.py` | 1–363 / 1–894 | Batched `mctx.gumbel_muzero_policy` wrapper, `raw_search` for `lax.scan`, interior logit masking, Sampled-MuZero `vmap` over K proposals + pytree embedding | thin adapter (rewrite for Equinox + `mctx>=0.0.6`) | **adapt** |
| 5 | `mcts_trader/jax_agent/titans_memory.py` | 234–290, 303–308, 419–450 | `jax.checkpoint` around `lax.scan` body + compute-fp32 / store-bf16 carry tape (halves scan VRAM) + `stop_gradient` on clip scale & carry | rewrite (idiom only) | **adapt** |
| 6 | `mcts_trader/jax_agent/checkpoint_io.py` + `train_phase2.py` | 671–757 / 168–236 | `param_fingerprint` (path-sorted sha256 over shape+dtype+bytes), post-restore shape-mismatch detector, fresh-init subtree merge for added heads | thin adapter | **adapt** |
| 7 | `tools/benchmarks/measure_{pci,vram}_bandwidth.py` + `profile_mcts_detailed.py` + `test_titans.py` | 54 / 52 / 196 / 112 | Standalone JAX H2D/D2H and VRAM bandwidth scripts, isolated JIT component timing with `block_until_ready`, finite-grad + init-identity smoke pattern | as-is (bandwidth) / thin adapter (timing/smoke) | **take** |
| 8 | `mcts_trader/data/synthetic_gpu.py` | 425–443 (443 total) | Pure-JAX on-device generator idiom: pre-sample noise, `lax.scan` over time, `@partial(jax.jit, static_argnames=...)` + `jax.vmap` over split keys | rewrite | **adapt** |
| 9 | `mcts_trader/jax_agent/path_solver.py` | 318–320 | `jax.lax.map` over RNG keys / batch chunks to cap peak VRAM at 1-chunk activation size | as-is (idiom) | **take** |
| 10 | `mcts_trader/jax_agent/trm_encoder_v3.py` | 341–370 | `_mingru_scan`: 3D pure-JAX parallel affine recurrence via `jax.lax.associative_scan` | as-is | **adapt** |
| 11 | `mcts_trader/jax_agent/trainer.py` | 1002–1042, 1670–1718 | Latent consistency loss (`stop_gradient` on online target, no EMA) + deferred metric host sync (keep JAX scalars in list, single sync per window) | rewrite | **adapt** |
| 12 | `mcts_trader/jax_agent/trainer_losses.py` | 153–236 | Per-head gradient norm logging and per-head clipping via `jax.tree_util.tree_map_with_path` | rewrite (`optax.tree.norm` + Equinox filter) | **adapt** |
| 13 | `mcts_trader/jax_agent/popart.py` | 1–160 (331 total) | `@struct.dataclass` EMA target normalizer | rewrite | **skip** |
| 14 | `mcts_trader/jax_agent/replay_buffer.py` | 1–438 | Preallocated GPU ring buffer + generation wrap-around validity mask; un-jitted `sample_batch`, no `donate_argnums`, per-call CPU->GPU aux upload | rewrite | **skip** |
| 15 | `diff_teacher/mamba/{ssm,mamba_flow,bimamba}.py` | 164 / 379 / 219 | Pure-JAX sequential/parallel SSM, `nn.remat` loop, `jax.nn.dot_product_attention`; `sequential_mode` is a no-op, parallel scan OOMs (18 GB+) | rewrite | **skip** |
| 16 | `diff_teacher/{conv_flow_matching,teacher,train}.py` | 593 / 637 / 785 | Dilated Conv1D OT-CFM generator + non-atomic `PyTreeCheckpointer` + unused `max_batch_in_memory` | rewrite | **skip** |
| 17 | `mcts_trader/jax_agent/atc.py` | 1–244 | Temporal InfoNCE; contains 3 bugs (einsum transpose mismatch, replacement sampling with anchor, `'hidden_state'` key fallback to `'value'`) | rewrite | **skip** |
| 18 | `mcts_trader/jax_agent/redo.py` | 1–280 | Dormant-neuron recycling; host Python Welford loop with per-layer `sample_count` bug, outgoing weights untouched, optimizer reset is a no-op stub | rewrite | **skip** |
| 19 | `mcts_trader/jax_agent/schedules.py` | 180–212 | `create_scheduled_optimizer` puts `add_decayed_weights` before `scale_by_adam` (coupled L2, not AdamW) | rewrite | **skip** |
| 20 | `tools/candle_lang/shard.py` | 1–44 | Uses `jax.device_put_sharded`, removed in JAX 0.12.2 | rewrite | **skip** |
| 21 | `tools/{profile_memory,benchmark_parallelization,parallel_epoch_training}.py` | 328 / 304 / 288 | Legacy torch memory estimator, CPU `MCTSWorkerPool`, deprecated Flax checkpoint averaging | rewrite | **skip** |

---

## Detailed findings (items 1–9)

### 1. Speed and compile practice

#### 1.1 Compilation cache, `XLA_FLAGS`, and `XLA_PYTHON_CLIENT_*`
- **Paths**: `train_jax_fast.py:15-39`, `train_phase2.py:29-42`, `tools/candle_lang/token_lm.py:378-379`, `tools/candle_lang/train_l4.py:15-20,306-309`, `tools/deploy/run_queue.sh:30-31,442-443`, `.claude/rules/10-compute-allocation.md:45-51`.
- **What it does**: Enables JAX's on-disk persistent XLA compilation cache before model/JIT calls, sets memory fraction via `os.environ.setdefault`, leaves `XLA_PYTHON_CLIENT_PREALLOCATE` at default `true`. `train_jax_fast.py:21-22` also sets `XLA_FLAGS=--xla_gpu_autotune_level=4 --xla_gpu_per_fusion_autotune_cache_dir=...` and `TF_GPU_ALLOCATOR=cuda_malloc_async`, whereas `train_phase2.py:34-35` removes `cuda_malloc_async` because it caused `ILLEGAL_ADDRESS` crashes under allocation churn.
- **Idiom (`train_jax_fast.py:21-39`)**:
```python
os.environ['XLA_FLAGS'] = f'--xla_gpu_autotune_level=4 --xla_gpu_per_fusion_autotune_cache_dir={_xla_cache}'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['JAX_COMPILATION_CACHE_DIR'] = _jax_cache

jax.config.update("jax_compilation_cache_dir", _jax_cache)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
```
- **API status (verified in `~/jepa-play/.venv`, JAX 0.12.2)**: `jax_compilation_cache_dir`, `jax_persistent_cache_min_entry_size_bytes` (default `0`), `jax_persistent_cache_min_compile_time_secs` (default `1.0`) all succeed with zero warnings. Note: `train_jax_fast.py:10` imports `jax` *before* setting `os.environ['XLA_FLAGS']` at line 21 (`XLA_FLAGS` must be set *before* `import jax`, as `train_phase2.py:33-44` does). `os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.7")` (`token_lm.py:379`) avoids clobbering wrapper settings.
- **Autotune level 4 verdict**:
  - Grep across all of `lore/` and `tasks/` found **zero crashes or lockups** attributed to `--xla_gpu_autotune_level=4` on Trader's RTX 3090 or CMP 90HX GPUs.
  - Observed effects in Trader: (1) noisy cuDNN autotune logs suppressed via `TF_CPP_MIN_LOG_LEVEL=2` (`lore/NOTES_20251231.md:67-68`), (2) 5th–6th significant-figure numerical drift between cold-start (27s) and hot-GPU (9.4s) runs attributed to cuDNN autotune kernel selection (`lore/notes_2026-05-23.md:11`, `tasks/BUGHUNT_769_2026-05-23.md:90`, `tasks/CROSSVALIDATE_769_2026-05-23.md:109-127`). No benchmark in Trader measured level 4 vs default level.
  - **Verdict**: **take** persistent cache (`jax_compilation_cache_dir` + `min_compile_time_secs=0` + `min_entry_size_bytes=-1`) and `setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ...)` with default `PREALLOCATE=true`; **skip** `cuda_malloc_async` and **skip** `--xla_gpu_autotune_level=4` by default for ViT-Tiny until a benchmark on the RTX 3090 measures a net speedup without kernel-selection regressions. **Coupling**: `as-is`.

#### 1.2 `jit` static vs traced args, `donate_argnums`, and closure capture
- **Paths**: `tools/candle_lang/train_l4.py:384-396`, `tools/candle_lang/token_lm.py:512-521`, `mcts_trader/data/synthetic_gpu.py:425-443`, `mcts_trader/jax_agent/sampled_search.py:266`, `train_phase2.py:1221-1397`.
- **What it does**: Captures config booleans/floats as Python closure constants so disabled branches are dead-code-eliminated at trace time; passes annealed loss weights (`entropy_w`, `bc_weight`, `entropy_coef`, `popart_mean/std`) as traced scalar arrays to avoid recompilation; uses `static_argnames` for shape-determining ints and hashable configs; uses `donate_argnums` **only** in `tools/candle_lang/{token_lm,train_l4}.py` and **only** on batch buffers (`xb`, `yb`) — never on `params`/`opt_state`.
- **Idiom (`tools/candle_lang/train_l4.py:386-396`)**:
```python
def _train_step(state, xb, valid, entropy_w):
    def loss_fn(p):
        out = state.apply_fn(p, xb)
        rl = recon_loss(out, xb, valid)
        el = entropy_loss(out["z_bound"], centers_dev, mask_dev, valid, temp=entropy_temp)
        return rl + entropy_w * el, (rl, el)
    (loss, (rl, el)), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    return state.apply_gradients(grads=grads), loss, rl, el
train_step = jax.jit(_train_step, donate_argnums=(1,))
```
- **API status**: `jax.jit(..., static_argnames=..., donate_argnums=...)` is current in JAX 0.12.2 (in Equinox, use `eqx.filter_jit(donate="warn")` or donate the updated state `(params, opt_state)` *only* when returning the same-shaped buffer in-place — note Trader's `train_l4.py:21-22` comment "donating params/opt_state would corrupt training" is a misconception; donating `(params, opt_state)` is standard in JAX when the caller immediately reassigns `state = new_state` and never reads the old reference, and halves steady-state param+opt VRAM).
- **Coupling**: `thin adapter`. **Verdict**: **take**.

#### 1.3 `lax.scan` over optimizer steps, `vmap`, and `lax.map`
- **Optimizer-step scan**: **Not present anywhere in Trader.** Every training loop (`trainer.py:1566`, `train_phase2.py:2035,2306`, `diff_teacher/train.py:331,452,585`, `tools/candle_lang/token_lm.py:535`, `train_l4.py:430`) runs a Python `for` loop calling a single-step `@jax.jit`. `jax.lax.scan` is used only for episode rollouts (`self_play.py:752`), synthetic time series (`synthetic_gpu.py:137-402`), MCTS hold rollouts (`sampled_search.py:416`), SSM/Titans recurrences (`ssm.py:62`, `titans_memory.py:450`), ODE Euler steps (`streaming.py:125,193`), and GAE (`returns.py:164`).
- **`vmap` use**: `sampled_search.py:431-434` (`jax.vmap(eval_one_candidate, in_axes=1, out_axes=0)(sampled_vecs)` over K candidates), `synthetic_gpu.py:441-443` (over `n_envs` RNG keys), `replay_buffer.py:419` (un-jitted `jax.vmap(get_sequence)`).
- **`lax.map` memory cap (`mcts_trader/jax_agent/path_solver.py:318-320`)**:
```python
keys = jax.random.split(key, n_passes)
all_policies = jax.lax.map(single_pass, keys)
```
Caps peak activation VRAM at 1 pass instead of `n_passes` simultaneous copies (also used with `jax.checkpoint` in TASK_786 chunked encoding, `lore/handoff_2026-05-30_786-oom-fix-tmux-orchestration.md:19-24`).
- **API status**: `jax.lax.scan`, `jax.vmap`, `jax.lax.map` are current in JAX 0.12.2. **Coupling**: `as-is` (idiom). **Verdict**: **take** (`lax.map` chunking + `vmap` over proposals); write your own `lax.scan` multi-step train loop if step dispatch overhead exceeds compute on ViT-Tiny.

#### 1.4 Mixed precision (`bf16`), rematerialisation, and gradient accumulation
- **Mixed precision (`bf16`)**:
  - Model layers (`muzero_model.py:495-509,740-758`, `trm_flax.py:16-50`): Flax `dtype=jnp.bfloat16, param_dtype=jnp.float32` (fp32 master weights, bf16 compute), with `nn.Embed` kept in `param_dtype=float32` and cast `.astype(self.dtype)` after lookup (`muzero_model.py:495-499,740`) to avoid scatter dtype warnings; head outputs cast back to `float32` (`muzero_model.py:37,71,106`). `lore/NOTES_20251231.md:125` measured `~1.0x` speedup on TRM (latency-bound small batches/MLPs).
  - Scan carry (`titans_memory.py:234-243,286-290,419-428`): stores `lax.scan` carry in `jnp.bfloat16` and upcasts to `jnp.float32` inside the body after `stop_gradient` ("compute fp32, store bf16"), halving reverse-mode tape memory (18.2 GB -> 9.1 GB; measured full step peak 11.87 GB vs ~19.4 GB on RTX 3090, `titans_memory.py:45-53`).
  - `lore/PRECISION_AND_PERFORMANCE.md:53,111` documents `jax.config.update("jax_default_matmul_precision", "bfloat16")` (commented out after early fp16/bf16 NaN in 101-bin categorical softmax).
- **Rematerialisation**:
  - `titans_memory.py:446-447`: `if self.use_remat: body = jax.checkpoint(body)` wrapped around a `lax.scan` body.
  - `diff_teacher/mamba/mamba_flow.py:120-126,139-147,307-315`: Flax `nn.remat(BiMambaBlockWithNorm)(...)` in a layer loop (note `HybridMambaFlow:113-145` constructs each block twice when `use_remat=True`).
- **Gradient accumulation**: **Not implemented anywhere in Trader.** `diff_teacher/config.py:105` declares `max_batch_in_memory: int = 64  # For gradient accumulation`, unused across `diff_teacher/`. Zero `optax.MultiSteps` calls exist in Trader (verified available in `optax==0.2.9`).
- **API status**: `jax.checkpoint` / `jax.remat` and `jax.config.update("jax_default_matmul_precision", ...)` are current in JAX 0.12.2 (`jax.remat` is a separate wrapper to `jax.checkpoint`, no deprecation warning). `nn.remat` is Flax Linen only (use `jax.checkpoint` / `eqx.filter_checkpoint` in Equinox).
- **Coupling**: `rewrite` (Flax Linen -> Equinox). **Verdict**: **adapt** (`jax.checkpoint` on scan/ViT blocks + fp32 params / bf16 compute + fp32 loss).

---

### 2. Train-step structure

- **State container**:
  - Flax `TrainState` subclass (`trainer.py:51-55`: `class TrainState(train_state.TrainState): step_count: int = 0`; `token_lm.py:510`; `train_l4.py:359`; `diff_teacher/teacher.py:219,242`) or plain `(params, opt_state)` tuple (`train_phase2.py:345,1376,1967-1971`).
  - **API status**: `flax.training.train_state.TrainState` is Flax Linen (not installed in `~/jepa-play/.venv`; Equinox uses `(model, opt_state)` or an `eqx.Module` pytree).
- **Optax chain, weight decay, multi-LR / frozen masks, EMA**:
  - Standard chain (`trainer.py:351-354`, `token_lm.py:501-509`, `diff_teacher/teacher.py:208-217`): `optax.chain(optax.clip_by_global_norm(clip), optax.adamw(learning_rate=sched, weight_decay=wd))` with `optax.warmup_cosine_decay_schedule(init_value=0.0, peak_value=lr, warmup_steps=..., decay_steps=total_steps, end_value=lr*0.1)`. Note the clamp `warmup_steps = min(warmup, max(total_steps - 1, 0))` (`token_lm.py:500`, `train_phase2.py:1123`) because Optax subtracts `warmup_steps` from `decay_steps`.
  - Multi-group LR + frozen subtrees (`train_phase2.py:290-335,1080-1206`):
```python
labels = jax.tree_util.tree_map_with_path(label_fn, params)
transforms = {
    'train': optax.chain(optax.clip_by_global_norm(0.5), optax.adamw(main_schedule, weight_decay=1e-4)),
    'encoder': encoder_opt,  # separate adamw schedule or optax.set_to_zero()
    'freeze': optax.set_to_zero(),
}
optimizer = optax.multi_transform(transforms, labels)
opt_state = optimizer.init(params)
```
  - **No bias/norm weight-decay exclusion mask** exists anywhere in Trader (`optax.adamw(..., mask=...)` is never used; `weight_decay` is applied to all leaves in the group).
  - **Bug in `schedules.py:201-212`**: `add_decayed_weights(weight_decay)` precedes `scale_by_adam()`, implementing Adam-L2 rather than decoupled AdamW.
  - **Per-head grad clipping** (`trainer_losses.py:153-236`): flattens via `flax.traverse_util.flatten_dict`, computes per-bucket `optax.global_norm`, rescales via `jax.tree_util.tree_map_with_path`.
  - **EMA**: **No parameter EMA** exists in Trader (`trainer.py:53`: `BUG-015 FIX: Removed target_params - was dead code`). For JEPA target encoder EMA in `~/jepa-play`, use `optax.incremental_update(online_params, target_params, step_size=1.0 - tau)` (verified present in `optax==0.2.9`).
  - **API status**: `optax.global_norm` emits `DeprecationWarning: optax.global_norm is deprecated in favor of optax.tree.norm` in `optax==0.2.9` (used at `trainer.py:1505`, `trainer_losses.py:139,143,147,201`, `train_phase2.py:392,1970`). All other Optax calls (`chain`, `multi_transform`, `set_to_zero`, `clip_by_global_norm`, `adamw`, `warmup_cosine_decay_schedule`, `softmax_cross_entropy*`, `huber_loss`, `zero_nans`) run without warnings in `optax==0.2.9`.
- **Metrics returned from inside `jit`**:
  - `trainer.py:1479,1670-1674,1712-1718`: returns `(new_state, metrics_dict)` from `jax.value_and_grad(..., has_aux=True)`, appends JAX scalar arrays to `history[key]` without calling `float()` inside the loop, converts in one pass at loop end.
  - `train_phase2.py:2403-2412` and `token_lm.py:543-544`: calls `jax.block_until_ready(metrics)` / `jax.block_until_ready(loss)` every step to fence async H2D uploads, then reads `float(v)`.
- **NaN/inf guards**:
  - `trainer.py:1571-1579,1677-1682`: checks batch `jnp.isnan(v).any() or jnp.isinf(v).any()` and `jnp.isnan(metrics['total_loss'])` every 50 iterations to amortize sync cost; raises `ValueError`.
  - `train_phase2.py:2063-2065`: epoch-end `np.isnan(avg['total_loss'])` -> break.
  - `train_phase2.py:1132-1139`: explicitly removed `optax.zero_nans()` after observing it masked an `inf`-grad bug in nested autodiff.
- **PRNGKey discipline**:
  - Uses legacy `jax.random.PRNGKey(seed)` + `key, subkey = jax.random.split(key)` per step (`trainer.py:1568,1660`, `token_lm.py:541`) and `jax.random.fold_in(rng, tag)` for deterministic per-node/per-step derivation (`sampled_search.py:718`, `diff_teacher/CLAUDE.md:45`). `jax.random.PRNGKey` still works in JAX 0.12.2 (zero warnings), though `jax.random.key` is the typed key API. Watch out for key-reuse bugs like `synthetic_gpu.py:264`.
- **Rollback on divergence**:
  - `train_jax_fast.py:2035-2052` + `mcts_trader/training/safe_checkpoint.py:761-804,909-937`: rolling metric degradation past `patience` and `rollback_threshold` calls `load_best_checkpoint()` and replaces `(params, opt_state, step_count)` on `trainer.state`. `trainer.py:2276-2293` provides `reset_optimizer_state` via `self.optimizer.init(state.params)`.
- **Coupling**: `thin adapter` (`multi_transform`, deferred metrics, NaN check, `warmup_cosine_decay_schedule`). **Verdict**: **take** (`multi_transform` + `set_to_zero`, deferred metric sync, `warmup_steps` clamp, explicit NaN abort); **skip** `schedules.py::create_scheduled_optimizer` and `optax.zero_nans`.

---

### 3. Problems hit and fixed (code and `lore/`)

1. `lore/notes_2026-01-23.md:62-75` + `mcts_trader/training/self_play.py:725-754`: Storing `(50, 400, 27, 64, 64)` observations as `lax.scan` output OOM'd at 4.4 GB; fixed by emitting 80 KB `window_starts` indices and reconstructing per-env.
2. `lore/notes_2026-01-23.md:145-155` + `mcts_trader/training/self_play.py:439`: Indexing `int(actions_jax[i])` inside a Python loop triggered 60,000+ GPU syncs/epoch; fixed by batch-converting once to NumPy before the loop.
3. `diff_teacher/mamba/ssm.py:141,154-156` + `lore/notes_2026-01-25.md:348,380`: `lax.associative_scan` on 4D `(B, L, d_inner, d_state)` OOM'd at 18 GB+; fixed by defaulting `use_parallel=False` (sequential `lax.scan`) and shrinking `d_state` 64->16.
4. `lore/notes_2026-02-01.md:132-162`: `lax.scan` over dynamic sequence length `T` in `path_solver.py` recompiled for every unique `T`; fixed by padding to static `max_len=512`, masking, scanning static length, and slicing output to `T`.
5. `lore/notes_2026-02-27.md:13` + `tools/candle_lang/train_l4.py:25-27,34`: Variable batch size `B` caused 10–60s JIT retraces; fixed by padding tail/variable batches to static `B` and masking padded rows out of the loss via `batch['valid']`.
6. `lore/notes_2026-02-27.md:33` + `tasks/TASK_699_imp_draft.md:47`: `lax.scan(..., unroll=4)` on a 50M-param scan body quadrupled XLA code size and compile time; fixed by using `unroll=2`.
7. `train_phase2.py:34-35`: `TF_GPU_ALLOCATOR=cuda_malloc_async` caused `ILLEGAL_ADDRESS` crashes under high allocation churn; fixed by removing it.
8. `train_phase2.py:2400-2403` + `tools/candle_lang/train_l4.py:23-24,441-442`: Host running ahead of GPU async execution caused `copy_stream->WaitFor(compute_stream)` crashes and un-freed buffer pileups; fixed by `jax.block_until_ready(metrics)` / `block_until_ready(loss)` after each step.
9. `tools/deploy/run_queue.sh:30-31` + `.claude/rules/10-compute-allocation.md:45-51` + `lore/notes_2026-04-22.md:398-401`: `XLA_PYTHON_CLIENT_MEM_FRACTION` is inert unless `XLA_PYTHON_CLIENT_PREALLOCATE=true`; leaving `PREALLOCATE=true` with `MEM_FRACTION=0.7` (no `ALLOCATOR=platform`) prevented fragmentation.
10. `mcts_trader/jax_agent/titans_memory.py:23-36,138-151,303-308` + `train_phase2.py:1132-1139`: Nested `jax.grad` inside `jax.checkpoint(lax.scan)` produced `grad_norm=inf` and unclipped `jnp.minimum` kink produced 2nd-order NaNs; fixed by closed-form inner gradient, truncated BPTT `stop_gradient` on carry, and `stop_gradient` on clip scale.
11. `mcts_trader/jax_agent/titans_memory.py:38-55,234-243,286-290` + `lore/notes_2026-05-19.md:108-127`: `lax.scan` fp32 carry tape OOM'd at ~18.2 GB (total ~19.4 GB); storing carry in `bf16` while computing in `fp32` + `jax.checkpoint` cut peak working set to 11.87 GB with no quality loss.
12. `lore/handoff_2026-05-30_786-oom-fix-tmux-orchestration.md:19-24` + `mcts_trader/jax_agent/path_solver.py:318-320`: Single-shot `(B*(K+1), ...)` encoder forward OOM'd at 11.6 GiB; chunking leading axis with `lax.map` + `jax.checkpoint` bounded peak VRAM to 1 chunk (`rel_delta <= 2.2e-5`).
13. `mcts_trader/jax_agent/muzero_model.py:495-499,740` + `lore/NOTES_20251231.md:64-65`: `nn.Embed(dtype=jnp.bfloat16)` emitted scatter dtype warnings; fixed by keeping `param_dtype=float32` and casting `.astype(self.dtype)` after lookup.
14. `lore/notes_2026-02-27.md:27`: Casting inputs to `bf16` outside a `dtype=float32` Flax model was a no-op because the encoder immediately ran `x.astype(self.dtype)`.
15. `train_phase2.py:1285-1293`: Masking logits with `jnp.finfo(float32).min` (`-3.4e38`) produced `-inf` in `target * log_softmax(logits)` CE when target had non-zero mass; fixed by `-1e9` plus target masking and renormalization.
16. `lore/notes_2026-05-23.md:11` + `tasks/CROSSVALIDATE_769_2026-05-23.md:109-127`: Cold-start vs hot-GPU cuDNN autotune selected different kernels (27s vs 9.4s), causing 5th–6th significant-figure numerical drift.
17. `train_jax_fast.py:1086-1087,1171,1183` + `lore/notes_2026-02-01.md:166-168`: Periodic `jax.clear_caches()` every 50 epochs and after data swaps to avoid XLA cache accumulation (note: forces disk-cache reload/re-trace on next call).
18. `lore/notes_2026-01-30.md:92`: Stale disk caches cleared manually with `rm -rf ~/.cache/jax/ .jax_cache/ .xla_cache/`.
19. `.claude/rules/10-compute-allocation.md:29-39` + `lore/notes_2026-06-06.md:447-448`: Exhausting VRAM/RAM on a display-driving RTX 3090 hard-locked the host with no OOM-killer entry; `safe_run.sh` caps RAM only, not VRAM.
20. `lore/notes_2026-06-22.md:82-89` + `lore/notes_2026-06-23.md:49-51`: `systemd-oomd` killed RAM-churning jobs on memory pressure (PSI) regardless of cgroup `MemoryMax`; solved by keeping arrays VRAM-resident or chunked.
21. `mcts_trader/jax_agent/checkpoint_io.py:10-16` + `mcts_trader/jax_agent/trainer.py:66-85,1749-1760`: `flax.training.checkpoints.restore_checkpoint` silently returns `target` unchanged on nonexistent/empty dirs, and `save_checkpoint` with `overwrite=True` deletes newer checkpoints while `overwrite=False` with `keep=N` silently deletes behind-max-step writes.
22. `CLAUDE.md:122-128`: `jax.lax.cond` inside `vmap` degrades to evaluating both branches / tracing issues; use `jnp.where` with `jnp.maximum(x, 1e-10)` division guards (and remember `jnp.where` evaluates both branches, so guard invalid denominators *before* division).

---

### 4. Self-supervised and representation pieces

#### 4.1 `mcts_trader/jax_agent/atc.py:1-244` (Temporal InfoNCE)
- **What it does**: L2-normalized InfoNCE over temporal pairs `(s_t, s_{t+k})` or noise-augmented pairs, plus a 2-layer `ATCProjector(128->64)`.
- **Verified bugs**:
  1. `atc.py:59`: `jnp.einsum('bd,bnd->bn', anchor, jnp.transpose(negatives, (0, 2, 1)))` transposes `(B, N, D)` to `(B, D, N)` then contracts as `'bnd'`, causing a shape error whenever `num_neg != dim`.
  2. `atc.py:139-143`: Negatives sampled with replacement via `jax.random.randint`, allowing self-collisions with the anchor/positive.
  3. `atc.py:216-223`: `create_atc_encoder_fn` checks `if 'hidden_state' in output:`, whereas `MuZeroNetworks.initial_inference` returns `'latent_state'`, silently falling back to `output.get('value')`.
  4. No EMA target encoder, no `stop_gradient` on positive/negatives.
- **Idiom (`atc.py:45-68`)**:
```python
anchor = anchor / (jnp.linalg.norm(anchor, axis=-1, keepdims=True) + 1e-8)
positive = positive / (jnp.linalg.norm(positive, axis=-1, keepdims=True) + 1e-8)
pos_sim = jnp.sum(anchor * positive, axis=-1) / temperature
all_logits = jnp.concatenate([pos_sim[:, None], neg_sim], axis=-1)
loss = -pos_sim + jax.nn.logsumexp(all_logits, axis=-1)
return jnp.mean(loss)
```
- **API status**: `jnp.linalg.norm`, `jax.nn.logsumexp` current in JAX 0.12.2; `ATCProjector` uses `flax.linen`.
- **Coupling**: `rewrite`. **Verdict**: **skip** (write 15-line InfoNCE / VICReg / SIGReg directly in JAX/Equinox).

#### 4.2 `mcts_trader/jax_agent/redo.py:1-280` (Dormant-neuron recycling)
- **What it does**: Tracks per-neuron activation CV on CPU via `DormancyMonitor`, re-initializes incoming `kernel` columns and zeros `bias` for neurons with `CV < threshold`.
- **Verified bugs**:
  1. `redo.py:68-84`: Pulls activations to host (`np.asarray`), loops `for i in range(batch_size)` in Python, and increments `self.sample_count += 1` inside `for name, act in activations.items():` — multiplying `sample_count` by the number of monitored layers.
  2. `redo.py:196-214`: Re-initializes incoming `kernel` columns only; does not zero outgoing weights in the next layer (unlike Sokar et al. 2023).
  3. `redo.py:225-248`: `reset_optimizer_for_recycled` is a no-op stub (`return opt_state`).
- **Idiom (`redo.py:201-208`)**:
```python
if value.ndim == 2 and value.shape[1] == len(mask):
    new_weights = jax.random.normal(rngs[rng_idx], value.shape) * init_scale
    rng_idx += 1
    mask_expanded = jnp.array(mask)[None, :]
    value = jnp.where(mask_expanded, new_weights, value)
```
- **API status**: Uses `flax.traverse_util` and `flax.core.freeze` (Flax Linen).
- **Coupling**: `rewrite`. **Verdict**: **skip**.

#### 4.3 Latent consistency loss (correction on file location)
- **Location correction**: `mcts_trader/jax_agent/trainer_losses.py` is **345 lines** (extracted from `trainer.py` in TASK_772.4) and contains NO consistency loss. The actual latent consistency loss is in **`mcts_trader/jax_agent/trainer.py:1002-1042`** (with weight `0.5` at `trainer.py:1136-1144`) and **`train_phase2.py:359-371, 1509-1514, 1611-1632`**.
- **What it does**: Regresses dynamics prediction `dynamics(h(s_t), a_t)` against online encoder target `h(s_{t+1})` via MSE.
  - **EMA target network**: **None** (`trainer.py:53` deleted unused `target_params`).
  - **`stop_gradient`**: **Yes** — both sites wrap the target latent in `jax.lax.stop_gradient` (contradicting the earlier grep-only note). `train_phase2.py:1509,1612-1613` also stops `params` and `latent_t`.
  - **Projection head**: **None** — direct MSE in `state_dim` latent space; `train_phase2.py:1616-1626` adds optional velocity-matching `(pred - z_t) vs (z_{t+1} - z_t)` because raw MSE collapsed toward identity.
- **Idiom (`mcts_trader/jax_agent/trainer.py:1032-1040`)**:
```python
true_latent_output = self.model.apply(
    {'params': params},
    observations[:, t],
    mode='initial_inference'
)
true_latent = jax.lax.stop_gradient(true_latent_output['latent_state'])

per_sample_consistency = jnp.mean((predicted_latent - true_latent) ** 2, axis=-1)
consistency_loss += jnp.sum(per_sample_consistency * valid_mask_float) / num_valid
```
- **API status**: `jax.lax.stop_gradient` is current in JAX 0.12.2.
- **Coupling**: `rewrite`. **Verdict**: **adapt** (keep the `stop_gradient` + velocity-residual idea; add EMA target via `optax.incremental_update` + predictor head for I-JEPA/LeJEPA).

#### 4.4 `mcts_trader/jax_agent/titans_memory.py:1-556`
- **What it does**: Depth-L MLP test-time memory updated per timestep inside `jax.lax.scan` via surprise-momentum GD, gated with minGRU (`GatedTemporalMemory`).
- **Reusable JAX idioms**:
  1. Analytical inner backward (`_batched_grad_M`, `_gelu_grad_tanh`, `titans_memory.py:113-201`) to avoid nested `jax.grad` inside `jax.checkpoint(lax.scan)`.
  2. Compute-fp32 / store-bf16 `lax.scan` carry (`titans_memory.py:234-243,286-290,419-428`).
  3. `stop_gradient` on clip scale factor (`titans_memory.py:306-308`) and scan carry (`240-243`).
  4. `jax.checkpoint(body)` around `lax.scan` body (`446-447`).
- **Idiom (`titans_memory.py:240-243, 288-290, 446-450`)**:
```python
M_params = jax.tree_util.tree_map(
    lambda x: jax.lax.stop_gradient(x).astype(jnp.float32), M_params)
# ... fp32 inner compute ...
new_M = tuple(M_i.astype(jnp.bfloat16) for M_i in new_M)
# In __call__:
if self.use_remat:
    body = jax.checkpoint(body)
(_, _), outputs = jax.lax.scan(body, (M_init_b, S_init_b), inputs)
```
- **API status**: `jax.checkpoint`, `jax.lax.scan`, `jax.lax.stop_gradient`, `jax.tree_util.tree_map` all current in JAX 0.12.2.
- **Coupling**: `rewrite` (Flax Linen module -> Equinox if memory block needed; idioms are domain-free). **Verdict**: **adapt** (lift the fp32-compute/bf16-carry + `jax.checkpoint(scan_body)` + `stop_gradient(clip_scale)` patterns).

#### 4.5 `diff_teacher/` (Conv + Mamba flow-matching generator)
- **Paths**: `diff_teacher/mamba/ssm.py:9-164`, `mamba/mamba_flow.py:58-379`, `mamba/bimamba.py:12-190`, `conv_flow_matching.py:1-593`, `teacher.py:190-370`, `train.py:1-785`, `test_all.py:524-596`, `generation/streaming.py:100-260`.
- **Scan implementation**: Pure JAX — **no custom kernel** (no Triton, Pallas, or CUDA kernel). `ssm.py` provides both sequential `lax.scan` (`ssm.py:62`) and parallel `lax.associative_scan` (`ssm.py:121`), defaulting to `use_parallel=False` (`ssm.py:141`) because materializing 4D `(B, L, d_inner, d_state)` OOM'd (~18 GB+). (Contrast with `mcts_trader/jax_agent/trm_encoder_v3.py:341-370`, where 3D `(T, N, D)` minGRU `lax.associative_scan` fits without OOM.)
- **Idiom (`diff_teacher/mamba/ssm.py:107-125`)**:
```python
def binary_operator(carry, element):
    a_prev, h_prev = carry
    a_curr, b_curr = element
    return (a_curr * a_prev, a_curr * h_prev + b_curr)

_, h = lax.associative_scan(binary_operator, (delta_A_t, delta_B_x_t), axis=0)
```
- **Other findings**:
  - `bimamba.py:66-79`: `sequential_mode=True` and `else:` contain identical code (no-op).
  - `bimamba.py:160-165`: uses `jax.nn.dot_product_attention(q, k, v, scale=scale)` (verified working in JAX 0.12.2, which also adds `implementation='cudnn'` FlashAttention on Ampere/3090).
  - `mamba_flow.py` is not wired into `diff_teacher/train.py:113` (CLI choices are `["conv", "transformer"]` only).
  - **Recorded throughput**: `lore/notes_2026-01-24.md:564-570` records **2,182,516 steps/sec (5.9 ms per 32 samples, seq_len=400)** from `diff_teacher/test_all.py:534-586` — that benchmark ran a **3.4M-param** transformer (`hidden_dim=256, num_layers=4`) single-step sampler, **not** the 302M Conv model. No throughput measurement for the 302M Conv model was found in `diff_teacher/` or `lore/` (`lore/notes_2026-01-26.md:378` logs only `epoch 96/100, loss stable ~0.5`).
- **API status**: `lax.associative_scan`, `lax.scan`, `jax.nn.dot_product_attention` current in JAX 0.12.2; `nn.remat` is Flax Linen only.
- **Coupling**: `rewrite`. **Verdict**: **skip** `diff_teacher/` modules; **take** `jax.nn.dot_product_attention(..., implementation='cudnn')` for ViT-Tiny attention.

---

### 5. GPU replay and data

#### 5.1 `mcts_trader/jax_agent/replay_buffer.py:1-438`
- **What it does**: Preallocates `(capacity, ...)` JAX device arrays (`63-68`), writes trajectories via `@jax.jit` `_update_buffer_slice` (`10-13`) with wrap-around split (`149-198`), tracks per-trajectory generation counters (`91,206-207`) to compute a `valid` boolean mask on wrap-around (`364-371`), and samples 50% recent + 50% uniform (`327-340`).
- **Defects found in code**:
  1. Does **not** use `lax.dynamic_update_slice`; uses scatter `buffer.at[indices].set(values)` inside `@jax.jit` with **no `donate_argnums=(0,)`** (`10-13`), so XLA cannot donate the input buffer across calls.
  2. `sample_batch()` (`298-421`) is **not** `@jax.jit`-compiled (`jax.vmap(get_sequence)` runs un-jitted every call).
  3. Lines `346-350` call `jnp.array(self._log_prices)` (and 3 other full-capacity `(capacity, n_assets)` NumPy arrays) on **every** `sample_batch()` call, re-transferring all auxiliary buffers CPU->GPU every training step.
- **Idiom (`replay_buffer.py:364-371` — only reusable piece, generation validity)**:
```python
gen_diff = current_generation - traj_gen
is_same_gen = gen_diff == 0
is_prev_gen_safe = (gen_diff == 1) & (current_position <= start_pos)
is_valid = is_same_gen | is_prev_gen_safe
```
- **API status**: `.at[].set()`, `jax.vmap`, `jax.random.randint` current in JAX 0.12.2.
- **Coupling**: `rewrite` (trading shapes + numpy aux arrays). **Verdict**: **skip** (for a latent-planning ring buffer, write a functional `eqx.Module`/dataclass pytree with `@jax.jit(donate_argnums=(0,))`, `lax.dynamic_update_slice`, and jitted sampling; for image datasets use installed `grain==0.2.19`).

#### 5.2 `mcts_trader/data/synthetic_gpu.py:1-443`
- **What it does**: Pure-JAX GPU generator for 15 synthetic market levels. Pre-generates noise tensors outside `lax.scan`, scans over `n_steps`, and batches across `n_envs` via `jax.vmap` inside `@partial(jax.jit, static_argnames=...)`.
- **Defect**: Line `264` (`_level_8`) reuses `key` for `init_trends` after already splitting `key` into `(k1, k2, k3)` at line `248`.
- **Idiom (`synthetic_gpu.py:425-443`)**:
```python
@partial(jax.jit, static_argnames=('n_envs', 'level', 'n_assets', 'n_steps'))
def generate_synthetic_on_device(key, n_envs, level, n_assets, n_steps, noise_level):
    keys = jax.random.split(key, n_envs)
    return jax.vmap(
        lambda k: _generate_single(k, level, n_assets, n_steps, noise_level)
    )(keys)
```
- **API status**: Current in JAX 0.12.2.
- **Coupling**: `rewrite` (domain is synthetic OHLCV prices; pattern transfers to synthetic toy simulators). **Verdict**: **adapt** (pattern only).

#### 5.3 Documented host<->device transfer pitfalls
- `self_play.py:439` (`lore/notes_2026-01-23.md:145-155`): per-element `int(jax_arr[i])` in loop -> 60k+ syncs/epoch; convert once as a batch.
- `self_play.py:725-765`: `jax.block_until_ready(trajectory_batch['rewards'])` before single `np.array(jnp.swapaxes(x, 0, 1))`; avoid transferring full obs tensors when indices suffice.
- `train_phase2.py:2400-2403`: `jax.block_until_ready(metrics)` fences async compute stream before next H2D `jnp.array()` (`copy_stream->WaitFor(compute_stream)` crash without fence).
- `tools/candle_lang/train_l4.py:431-442`: `np.ascontiguousarray(..., dtype=...)` into `jax.device_put(...)`, then `jax.block_until_ready(loss)` to prevent async input buffer pileup.
- `trainer.py:1670-1674,1712-1718`: store metric JAX arrays in list and convert with `float()` once at loop end instead of every step.

---

### 6. Search and planning (`mctx_search.py`, `sampled_search.py`)

#### 6.1 `mcts_trader/jax_agent/mctx_search.py:1-363`
- **What it does**: Wraps `mctx.gumbel_muzero_policy` (default) and `mctx.muzero_policy` for a batch of roots `(B, ...)`. Provides both `self.search_fn = jax.jit(self._search)` (`__call__`) and un-jitted `raw_search()` (`274-276`) so search fuses inside an outer `jax.lax.scan`.
- **Exact `mctx` wiring (`mctx_search.py:134-140, 198-235`)**:
```python
root = mctx.RootFnOutput(
    prior_logits=root_output['policy_logits'],  # (B, A)
    value=self._categorical_to_scalar(root_output['value']),  # (B,)
    embedding=root_output['latent_state'],      # (B, D) or arbitrary pytree with leading B
)
# recurrent_fn(params, rng_key, action: (B,), embedding) -> (RecurrentFnOutput, next_embedding)
policy_output = mctx.gumbel_muzero_policy(
    params=params, rng_key=rng, root=root, recurrent_fn=recurrent_fn,
    num_simulations=self.num_simulations,
    max_num_considered_actions=self.max_num_considered_actions,
    qtransform=mctx.qtransform_by_parent_and_siblings,
    gumbel_scale=self.gumbel_scale,
    invalid_actions=~action_mask.astype(bool) if action_mask is not None else None,
)
```
- **Gotchas documented/observed**:
  1. `mctx_search.py:100-108,123-132`: `invalid_actions` in `mctx.gumbel_muzero_policy` masks **root selection only**; interior selection reads `RecurrentFnOutput.prior_logits` directly, so `recurrent_fn` must mask `prior_logits` with `jnp.finfo(prior_logits.dtype).min`.
  2. `mctx_search.py:242` (bug): `muzero_policy` branch passes `invalid_actions=~action_mask` without `.astype(bool)` (bitwise NOT on `int8` turns `1` into `-2`, truthy).
  3. `sampled_search.py:783-786`: `policy_output.action` is Gumbel-noised for exploration; deterministic eval selects `jnp.argmax(policy_output.action_weights, axis=-1)` via `jnp.where(deterministic, argmax_idx, gumbel_idx)`.

#### 6.2 `mcts_trader/jax_agent/sampled_search.py:1-894`
- **What it does**: Sampled-MuZero over high-dimensional/vector actions (`(B, n_assets)`). Samples `K` candidate vectors `(B, K, n_assets)` at the root (or per interior node via `embedding={'latent': latent, 'cand_vecs': sampled_vecs}` at `687-736`), feeds log-uniform `prior_logits = jnp.zeros((B, K))` (`334`, empirical prior `n_a/K`), and gathers chosen candidate `k` in `recurrent_fn` via `jnp.take_along_axis`. In `leaf_eval='true-env'` mode (`431-434,660-684`), precomputes all `K` candidates in one `jax.vmap(eval_one_candidate, in_axes=1, out_axes=0)(sampled_vecs)` and runs `mctx.gumbel_muzero_policy(..., max_depth=1)` with an O(1) lookup `recurrent_fn`.
- **API status**: **`mctx==0.0.5` is BROKEN on JAX 0.12.2** — `mctx/_src/policies.py:480` calls removed `jax.tree_map`. Installing/upgrading `mctx` to a JAX-0.12-compatible release (or patching `jax.tree_map` -> `jax.tree.map`) is required before using `mctx` in `~/jepa-play`. `mctx` is not currently installed in `~/jepa-play/.venv`.
- **Coupling**: `thin adapter` (strip categorical 401-bin decode, trading `book`, and `n_assets*5` reshaping). **Verdict**: **adapt**.

#### 6.3 Minimal interface for a JEPA predictor to plug into `mctx`
To plug a JEPA encoder `f_enc` + action-conditioned latent predictor `f_pred` into `mctx.gumbel_muzero_policy` in a toy simulator (batch size `B`, discrete action count `A` or `K` sampled continuous action proposals):

1. **Root encoding** `encode_root(model, obs) -> mctx.RootFnOutput`:
   - Input: `obs` with leading dim `B`.
   - Outputs:
     - `embedding`: latent `z_0` of shape `(B, D)` (or pytree with leading dim `B`, e.g., `{'z': (B, D), 'cands': (B, K, D_a)}` for continuous/sampled actions).
     - `value`: scalar value estimate `V(z_0)` of shape `(B,)` `float32` (from a value head, negative goal distance `-||z_0 - z_goal||`, or `jnp.zeros((B,))` if pure reward-to-go).
     - `prior_logits`: shape `(B, A)` `float32` (learned policy head, or `jnp.zeros((B, A))` for uniform prior / Sampled-MuZero over `K` proposals).
2. **Latent transition (`recurrent_fn`)** `recurrent_fn(model, rng, action, embedding) -> Tuple[mctx.RecurrentFnOutput, next_embedding]`:
   - Inputs: `model` (params/Equinox module), `rng`, `action` of shape `(B,)` `int32` (discrete action id or candidate index `0..K-1`), `embedding` (`z_t` of shape `(B, D)`).
   - Compute: `z_next = f_pred(z_t, a_t)` (gather continuous `a_t = take_along_axis(cands, action)` if sampled).
   - Outputs:
     - `RecurrentFnOutput(reward, discount, prior_logits, value)`:
       - `reward`: `(B,)` `float32` (learned reward head `r(z_t, a_t)` or latent goal progress `-(||z_next - z_goal|| - ||z_t - z_goal||)`).
       - `discount`: `(B,)` `float32` (e.g., `jnp.full((B,), gamma)` or `gamma * (1.0 - done_prob)`).
       - `prior_logits`: `(B, A)` `float32` (uniform zeros or policy head, masked at interior nodes if needed).
       - `value`: `(B,)` `float32` (value head `V(z_next)` or `-||z_next - z_goal||`).
     - `next_embedding`: `z_next` (same pytree structure and shapes as `embedding`).

---

### 7. Checkpointing

Four distinct checkpointing paths exist across Trader. **Async saving is NOT used anywhere** (zero `AsyncCheckpointer` or `wait_until_finished()` calls). **RNG keys are NOT saved** in any of the four paths.

| Path | Backend | Saved contents | Async | Different-shape / partial restore |
|---|---|---|---|---|
| `trainer.py:1721-2250` + `checkpoint_io.py:1-941` | `flax.training.checkpoints` (Orbax backend on `flax==0.10.7`) | `TrainState` (`params`, `opt_state`, `step`, `step_count`) + `trainer_metadata[_<step>].json` (`entropy_coef`, arch flags, `param_fingerprint`, optional `frame_symbols_sha256`) + `popart_state.npz` | No | `restore_checkpoint(target=...)` overwrites matching leaves at foreign shape, keeps fresh-init for missing leaves, drops extra leaves. `checkpoint_io.py:671-720` (`loaded_param_shape_defect`) detects foreign shapes post-restore and refuses (`CheckpointRefusalError`); explicitly cannot detect missing/extra leaves (`687-703`). |
| `safe_checkpoint.py:884-955` | `ocp.StandardCheckpointer` with `pickle` fallback | `ckpt_data` dict (`params`, `opt_state`, `step_count`) + `metadata.json` | No | None (`checkpointer.restore(path / 'model')` without target/transforms). |
| `train_phase2.py:1977-2000, 168-236` | `pickle.dump` / `pickle.load` | `params`, `config`, `epoch`, `metrics`, optional `popart_state` (no `opt_state`) | No | `initialize_missing_aux_heads` (`168-236`): runs `model.init(...)` on dummy input and merges missing top-level/nested subtrees into loaded `params`. |
| `diff_teacher/teacher.py:513-577` | `ocp.PyTreeCheckpointer` (`shutil.rmtree` before overwrite — non-atomic) | `generator_state`, `encoder_state` (`TrainState`) + `curriculum.json` + `config.json` | No | None (`checkpointer.restore(..., item=state)`). |

- **Idiom worth lifting (`checkpoint_io.py:723-757`, `param_fingerprint`, plus `loaded_param_shape_defect` at `708-720`)**:
```python
leaves_with_path = jax.tree_util.tree_flatten_with_path(params)[0]
keyed = sorted(
    ((jax.tree_util.keystr(p), np.asarray(v)) for p, v in leaves_with_path),
    key=lambda kv: kv[0])
h = hashlib.sha256()
for key, arr in keyed:
    h.update(key.encode("utf-8"))
    h.update(repr(arr.shape).encode("utf-8"))
    h.update(str(arr.dtype).encode("utf-8"))
    h.update(np.ascontiguousarray(arr).tobytes())
return h.hexdigest()
```
- **API status**:
  - `flax.training.checkpoints` emits deprecation warning (`flax/training/checkpoints.py:709,856`) in favor of Orbax; `checkpoint_io.py:86` calls private `flax.training.checkpoints._is_orbax_checkpoint`.
  - `jax.tree_util.tree_flatten_with_path` and `jax.tree_util.keystr` are current in JAX 0.12.2 (zero warnings).
  - For Equinox in `~/jepa-play`, use `eqx.tree_serialise_leaves` / `eqx.tree_deserialise_leaves` (or current `orbax.checkpoint.CheckpointManager` with `StandardSave`/`StandardRestore` if async checkpointing is needed) + `param_fingerprint` + explicit RNG key in saved state + shape/leaf-set verification.
- **Coupling**: `thin adapter` (`param_fingerprint`, `loaded_param_shape_defect`, `initialize_missing_aux_heads`); `skip` the Flax/Orbax path-defensive machinery (`checkpoint_io.py:1-665`, FIFO walks). **Verdict**: **adapt** (`param_fingerprint` + shape/leaf check + subtree merge).

---

### 8. Package versions and upgrade breakage (Trader -> JAX 0.12.2 / Optax 0.2.9)

| Package | `requirements.txt` | `requirements.frozen.txt` & `trader_env` `.dist-info` | `~/jepa-play/.venv` `.dist-info` | Status for Dec 2026 | Verified breakage on JAX 0.12.2 / Optax 0.2.9 |
|---|---|---|---|---|---|
| `python` | — | `3.10` | `3.12` | Old (3.10 near EOL) | None in Trader JAX code |
| `jax` | `>=0.4.0` | `0.6.2` | `0.12.2` | 6 minor versions behind | `jax.tree_map`, `jax.tree_leaves`, `jax.tree_flatten`, `jax.linear_util`, `jax.device_put_sharded`, `jax.sharding.PositionalSharding`, `jax.random.KeyArray`, `jax.core.{find_top_trace,get_opaque_trace_state,thread_local_state}` are **REMOVED** in 0.12.2 (verified live). Breaks `tools/candle_lang/shard.py:44` (`device_put_sharded`). |
| `jaxlib` | `>=0.4.0` | `0.6.2` (`jax-cuda12-pjrt/plugin==0.6.2`) | `0.12.2` (`jax-cuda12-pjrt/plugin==0.12.2`) | 6 minor versions behind | Must match `jax==0.12.2`. |
| `flax` | `>=0.7.0` | `0.10.7` | not installed (`equinox==0.13.8`) | Old & incompatible with JAX 0.12.2 | **`flax==0.10.7` breaks on JAX 0.12.2**: `flax/core/tracers.py:24,30` and `flax/nnx/tracers.py:28` call removed `jax.core.find_top_trace`, `get_opaque_trace_state`, `thread_local_state`. Also `flax.training.checkpoints` is deprecated. Must upgrade Flax if using NNX, or stay on Equinox. |
| `optax` | `==0.2.6` (pinned for pruned `easy_trainer.py::rebuild_optimizer_state`, `TASK_675 #15`) | `0.2.6` | `0.2.9` | Minor lag | `optax.global_norm` emits `DeprecationWarning` in 0.2.9 (use `optax.tree.norm`). Note: `optax.adamw` chain state layout `['EmptyState', ('ScaleByAdamState', 'EmptyState', 'ScaleByScheduleState')]` did not change between 0.2.6 and 0.2.9, and `easy_trainer.py` is already pruned. |
| `orbax-checkpoint` | not listed | `0.11.30` | not installed | Old | References removed `jax.sharding.PositionalSharding` (`orbax/checkpoint/_src/metadata/sharding.py:357`) and legacy `PyTreeCheckpointer`/untyped `save`/`restore` APIs. Upgrade before using on JAX 0.12.2. |
| `chex` | `>=0.1.7` | `0.1.90` | `0.1.92` | Minor lag | `chex.PRNGKey` and `chex.dataclass` verified working in `0.1.92` on JAX 0.12.2 with zero warnings. |
| `mctx` | `>=0.0.3` | `0.0.5` | not installed | Broken on JAX 0.12.2 | **`mctx==0.0.5` crashes on JAX 0.12.2**: `mctx/_src/policies.py:480` calls removed `jax.tree_map`. Upgrade to `mctx>=0.0.6` (or a JAX-0.12-compatible commit) before importing. |
| `numpy` | `>=1.25.0` | `1.26.4` | `2.5.5` | Major version behind (`1.x` -> `2.x`) | No removed NumPy 1.x aliases (`np.in1d`, `np.trapz`, `np.product`, `np.row_stack`) found in Trader's JAX modules. |

---

### 9. Other JAX-reusable scripts (with line counts)

| Path | Lines | What | Coupling | Verdict |
|---|---:|---|---|---|
| `tools/candle_lang/token_lm.py` | 655 | Decoder-only causal transformer LM trainer in JAX: pre-loop VRAM envelope calculator (`476-496`), `setdefault` `MEM_FRACTION`, `donate_argnums=(1, 2)` on `(xb, yb)`, `block_until_ready`, AdamW + warmup-cosine | thin adapter | **take** (harness pattern) |
| `tools/candle_lang/train_l4.py` | 768 | Streamed masked-loss JAX trainer: padded tail batches (`valid` mask) so JIT never retraces, host-annealed scalar weight as traced arg (`371-396`), `donate_argnums=(1,)` on `xb` | thin adapter | **take** (harness pattern) |
| `tools/benchmarks/measure_pci_bandwidth.py` | 54 | JAX `device_put` H2D and `np.array` D2H PCIe bandwidth benchmark (GB/s, ms/transfer) | as-is | **take** |
| `tools/benchmarks/measure_vram_bandwidth.py` | 52 | JAX `@jax.jit` `a + b` effective VRAM bandwidth benchmark (GB/s) | as-is | **take** |
| `tools/benchmarks/profile_mcts_detailed.py` | 196 | Isolated `@jax.jit` component latency profiler (warmup + 100-iter `perf_counter` + `.block_until_ready()`) | thin adapter | **adapt** |
| `tools/benchmarks/profile_bottleneck.py` | 162 | `Timer` decorator + step breakdown with `.block_until_ready()` (coupled to `VectorBTTradingEnv` + `MuZeroNetworks`) | thin adapter | **adapt** (`Timer` only) |
| `tools/benchmarks/test_titans.py` | 112 | Standalone JAX smoke pattern: finite-grad leaf census (`tree_flatten_with_path`), step-0 identity check, JIT+remat forward/backward check | thin adapter | **adapt** |
| `tools/ram_stress_verify.py` | 63 | Pure-NumPy blake2b RAM corruption stressor (no JAX/torch) | as-is | **take** (hardware check) |
| `tools/candle_lang/shard.py` | 44 | Single-GPU bypass + multi-GPU `device_put_sharded` (**broken in JAX 0.12.2**) | rewrite | **skip** |
| `tools/profile_memory.py` | 328 | Legacy `import torch` arithmetic estimator hardcoded to 7M TRM | rewrite | **skip** |
| `tools/profile_training.py` | 322 | Already scouted in `2026-12-21_trader-tooling-scout.md` (nvidia-smi + psutil PID sampler) | as-is | already covered |
| `tools/benchmark_parallelization.py` | 304 | Benchmarks CPU `MCTSWorkerPool` vs serial | rewrite | **skip** |
| `tools/parallel_epoch_training.py` | 288 | Multi-process training + deprecated `flax.training.checkpoints` parameter averaging | rewrite | **skip** |

---

## (b) Top 5 to lift for `~/jepa-play`

1. **Single-GPU JAX train-loop contract + persistent compile cache** (`tools/candle_lang/token_lm.py:378-379,476-546`, `train_l4.py:378-444`, `train_jax_fast.py:23-39`, `train_phase2.py:34-39,2400-2403`)
   - **Action**: **adapt** into `~/jepa-play`'s base training runner (Equinox `eqx.filter_jit` + `eqx.filter_value_and_grad`).
   - **Concrete lift**: Before `import jax`, set `os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.7")`, leave `XLA_PYTHON_CLIENT_PREALLOCATE` untouched (default `true`), omit `TF_GPU_ALLOCATOR=cuda_malloc_async`, set `JAX_COMPILATION_CACHE_DIR` plus `jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)` and `jax_persistent_cache_min_compile_time_secs=0`. Print the pre-loop param+opt VRAM envelope (`3 * param_bytes` for fp32 AdamW). Pad tail batches to static `B` with a `valid` loss mask so JIT never retraces. Pass annealed weights as traced scalars. Call `jax.block_until_ready(loss)` (or fence every N steps) before H2D uploads and defer metric `float()` conversion out of the inner step. Replace `optax.global_norm` with `optax.tree.norm`.
   - **Check first**: Confirm `eqx.filter_jit(donate="warn")` donates `(model, opt_state)` cleanly on Equinox 0.13.8 + JAX 0.12.2 (halving resident model+opt copy overhead) and measure cold vs warm compile time with `.jax_cache` on a ViT-Tiny step.

2. **Frozen-backbone + multi-LR optimizer masking via `optax.multi_transform`** (`train_phase2.py:290-335, 1080-1206`)
   - **Action**: **adapt** for distillation against frozen embeddings and training a language decoder on a frozen JEPA latent.
   - **Concrete lift**: Build a label pytree with `jax.tree_util.tree_map_with_path(label_fn, params)` routing frozen subtrees to `optax.set_to_zero()`, trainable heads to `optax.adamw(warmup_cosine_decay_schedule(...))`, and optionally separate backbone/decoder LRs. Add a weight-decay `mask` inside `optax.adamw` excluding 1D biases/LayerNorm scales (Trader omits this). Clamp `warmup_steps = min(warmup, max(total_steps - 1, 0))` (`token_lm.py:500`).
   - **Check first**: Print leaf counts per label group (`train_phase2.py:1200-1203`) at startup and verify frozen leaves have exact bit-identical `param_fingerprint` after 5 train steps.

3. **Latent-planning `mctx` wrapper (Gumbel MuZero + Sampled-MuZero)** (`mcts_trader/jax_agent/mctx_search.py:1-363`, `sampled_search.py:266-345,410-436,687-790`)
   - **Action**: **rewrite** (~100 lines) against Equinox modules implementing the 2-function JEPA interface in §6.3.
   - **Concrete lift**: Copy the `RootFnOutput` / `RecurrentFnOutput` batch wiring, `mctx.gumbel_muzero_policy` + `qtransform_by_parent_and_siblings`, `raw_search` (for `lax.scan` episode fusion), interior logit masking in `recurrent_fn`, deterministic eval `jnp.argmax(policy_output.action_weights, axis=-1)`, and the `sampled_search.py` `K`-candidate `vmap` + uniform `1/K` prior pattern for continuous action spaces.
   - **Check first**: `mctx` is not installed in `~/jepa-play/.venv`, and Trader's `mctx==0.0.5` crashes on JAX 0.12.2 (`jax.tree_map` removed at `mctx/_src/policies.py:480`). Verify the `mctx` version available for JAX 0.12.2 before writing the wrapper.

4. **Memory-bounded `jax.checkpoint` + `lax.map` + bf16 compute/carry patterns** (`mcts_trader/jax_agent/titans_memory.py:234-243,286-290,303-308,446-447`, `path_solver.py:318-320`, `diff_teacher/mamba/bimamba.py:160-165`)
   - **Action**: **adapt** as reusable primitives for ViT-Tiny training, long-rollout planning, and teacher embedding extraction.
   - **Concrete lift**: Use `jax.nn.dot_product_attention(..., implementation='cudnn')` (FlashAttention on RTX 3090 in JAX 0.12.2), `jax.checkpoint` (`eqx.filter_checkpoint`) on transformer/scan blocks when batch or sequence length pushes 24 GB VRAM, `jax.lax.map` for chunked teacher/encoder passes, and the fp32-compute / bf16-storage carry rule for any recurrent/scanned latent rollout. Wrap any custom clipping scale in `jax.lax.stop_gradient` if differentiated through.
   - **Check first**: Verify `jax.nn.dot_product_attention(..., implementation='cudnn')` runs in `bfloat16` on the RTX 3090 (Ampere sm_86) with `jax==0.12.2` and measure step ms vs `implementation='xla'`.

5. **Checkpoint fingerprinting, shape/leaf verification, and partial-head merge** (`mcts_trader/jax_agent/checkpoint_io.py:671-757`, `train_phase2.py:168-236`, `tools/benchmarks/measure_{pci,vram}_bandwidth.py`)
   - **Action**: **copy** `measure_{pci,vram}_bandwidth.py` as-is for baseline hardware sanity; **adapt** `param_fingerprint` + `loaded_param_shape_defect` + `initialize_missing_aux_heads` (~60 lines) around `eqx.tree_serialise_leaves` (or upgraded Orbax).
   - **Concrete lift**: Hash sorted `(jax.tree_util.keystr(p), shape, dtype, contiguous_bytes)` at both save and load time, write JSON sidecar with `{step, param_fingerprint, git_sha, rng_key_state, config}`, refuse on shape OR key-set mismatch unless an explicit `allow_partial=True` merge path is requested (for attaching a language decoder or new probe head onto a frozen JEPA checkpoint).
   - **Check first**: Confirm `jax.tree_util.tree_flatten_with_path` produces stable path keys on Equinox `eqx.filter(model, eqx.is_array)` pytrees across Python restarts, and serialize the PRNG key explicitly (Trader omitted RNG state in all 4 checkpoint paths).

---

## (c) What to skip and why

- **`mcts_trader/jax_agent/atc.py`** (244 lines): 3 bugs (`einsum` transpose shape mismatch at L59, replacement negative sampling with self-collision at L139-143, `'hidden_state'` key mismatch falling back to value logits at L216-223); no EMA or `stop_gradient`.
- **`mcts_trader/jax_agent/redo.py`** (280 lines): host-side Python Welford loop with `sample_count` inflated by layer count (L73-84), outgoing weights not zeroed (L196-214), `reset_optimizer_for_recycled` is a no-op stub (L225-248), Flax Linen `FrozenDict` coupling.
- **`mcts_trader/jax_agent/replay_buffer.py`** (438 lines): scatter write lacks `donate_argnums` (full-array copy per write), `sample_batch` is un-jitted and re-uploads 4 full-capacity NumPy arrays CPU->GPU on every call; use `grain==0.2.19` for datasets or write a 60-line `dynamic_update_slice` + `donate_argnums` ring buffer.
- **`diff_teacher/`** (`ssm.py`, `mamba_flow.py`, `bimamba.py`, `conv_flow_matching.py`, `teacher.py`, `train.py`): Flax Linen, no custom kernels, parallel `associative_scan` OOMs at 18 GB+, `bimamba.py:66-79` `sequential_mode` is a no-op, Mamba not wired into `train.py`, `max_batch_in_memory` grad accum never implemented, non-atomic `shutil.rmtree` checkpointing.
- **`mcts_trader/jax_agent/checkpoint_io.py:1-665` + `trainer.py` Flax checkpointing**: built around deprecated `flax.training.checkpoints` and its private `_is_orbax_checkpoint` symbol (L86), plus defensive FIFO-walk code specific to Flax/Orbax directory-glob hazards.
- **`mcts_trader/jax_agent/schedules.py:180-212`**: `add_decayed_weights` before `scale_by_adam` implements coupled L2 instead of AdamW.
- **`train_jax_fast.py:21-22`** (`TF_GPU_ALLOCATOR=cuda_malloc_async` and `--xla_gpu_autotune_level=4`): `cuda_malloc_async` caused `ILLEGAL_ADDRESS` crashes (`train_phase2.py:34-35`); autotune level 4 has no measured RTX 3090 speedup in Trader and caused cold/hot kernel-selection drift.
- **`train_jax_fast.py:1087,1171,1183`** (periodic `jax.clear_caches()`): forces JIT re-trace/disk-cache reloads every 50 epochs; unnecessary with fixed static shapes.
- **`tools/candle_lang/shard.py`** (44 lines): calls `jax.device_put_sharded`, removed in JAX 0.12.2; single RTX 3090 does not need multi-device sharding.
- **`tools/profile_memory.py`** (328 lines, legacy `import torch` + hardcoded 7M TRM), **`tools/benchmark_parallelization.py`** (304 lines, CPU `MCTSWorkerPool`), **`tools/parallel_epoch_training.py`** (288 lines, deprecated Flax checkpoint averaging), **`mcts_trader/jax_agent/popart.py`** (331 lines, RL value-scale specific; weight correction disabled for categorical heads).

---

## (d) Files read (with exact line ranges) and files not read

### Files read
- `notes/2026-12-21_trader-tooling-scout.md`: L1–76 (full)
- `Trader/requirements.txt`: L1–34 (full)
- `Trader/requirements.frozen.txt`: L1–254 (full)
- `Trader/CLAUDE.md`: L1–158 (full)
- `Trader/.claude/rules/10-compute-allocation.md`: L1–89 (full)
- `Trader/mcts_trader/CLAUDE.md`: L1–53 (full)
- `Trader/diff_teacher/CLAUDE.md`: L1–57 (full)
- `Trader/lore/PRECISION_AND_PERFORMANCE.md`: L1–134 (full)
- `Trader/lore/NOTES_20251231.md`: L1–144 (full)
- `Trader/lore/handoff_2026-05-30_786-oom-fix-tmux-orchestration.md`: L1–106 (full)
- `Trader/lore/notes_2026-01-23.md`: L55–150
- `Trader/lore/notes_2026-01-24.md`: L540–585
- `Trader/lore/notes_2026-01-25.md`: L335–420
- `Trader/lore/notes_2026-01-26.md`: L355–420
- `Trader/lore/notes_2026-01-30.md`: L75–105
- `Trader/lore/notes_2026-02-01.md`: L115–280
- `Trader/lore/notes_2026-02-27.md`: L1–120
- `Trader/lore/notes_2026-04-22.md`: L385–415
- `Trader/lore/notes_2026-05-19.md`: L105–140
- `Trader/lore/notes_2026-06-06.md`: L345–455
- `Trader/lore/notes_2026-06-17.md`: L175–222
- `Trader/train_jax_fast.py`: L1–120, L1075–1195, L2000–2080
- `Trader/train_phase2.py`: L1–395, L1075–2500
- `Trader/train_diff_teacher_small.sh`: L1–31 (full)
- `Trader/mcts_trader/jax_agent/trainer.py`: L1–420, L950–1200, L1450–2050, L2180–2293
- `Trader/mcts_trader/jax_agent/trainer_losses.py`: L1–345 (full)
- `Trader/mcts_trader/jax_agent/schedules.py`: L1–212 (full)
- `Trader/mcts_trader/jax_agent/muzero_model.py`: L1–160, L355–410, L450–655, L680–760
- `Trader/mcts_trader/jax_agent/trm_flax.py`: L1–120
- `Trader/mcts_trader/jax_agent/trm_encoder_v3.py`: L1–370 (full)
- `Trader/mcts_trader/jax_agent/atc.py`: L1–244 (full)
- `Trader/mcts_trader/jax_agent/redo.py`: L1–280 (full)
- `Trader/mcts_trader/jax_agent/titans_memory.py`: L1–556 (full)
- `Trader/mcts_trader/jax_agent/replay_buffer.py`: L1–438 (full)
- `Trader/mcts_trader/jax_agent/mctx_search.py`: L1–363 (full)
- `Trader/mcts_trader/jax_agent/sampled_search.py`: L1–894 (full)
- `Trader/mcts_trader/jax_agent/checkpoint_io.py`: L1–941 (full)
- `Trader/mcts_trader/jax_agent/popart.py`: L1–160
- `Trader/mcts_trader/jax_agent/path_solver.py`: L295–340
- `Trader/mcts_trader/data/synthetic_gpu.py`: L1–443 (full)
- `Trader/mcts_trader/training/self_play.py`: L580–785
- `Trader/mcts_trader/training/safe_checkpoint.py`: L875–965
- `Trader/diff_teacher/mamba/ssm.py`: L1–164 (full)
- `Trader/diff_teacher/mamba/mamba_flow.py`: L1–379 (full)
- `Trader/diff_teacher/mamba/bimamba.py`: L1–190
- `Trader/diff_teacher/conv_flow_matching.py`: L1–220, L500–593
- `Trader/diff_teacher/teacher.py`: L190–370, L470–637
- `Trader/diff_teacher/train.py`: L1–785 (full)
- `Trader/diff_teacher/test_all.py`: L515–600
- `Trader/diff_teacher/generation/streaming.py`: L100–260
- `Trader/tools/candle_lang/token_lm.py`: L1–60, L470–560
- `Trader/tools/candle_lang/train_l4.py`: L1–50, L350–455
- `Trader/tools/candle_lang/shard.py`: L1–44 (full)
- `Trader/tools/benchmarks/measure_pci_bandwidth.py`: L1–54 (full)
- `Trader/tools/benchmarks/measure_vram_bandwidth.py`: L1–52 (full)
- `Trader/tools/benchmarks/profile_bottleneck.py`: L1–162 (full)
- `Trader/tools/benchmarks/profile_mcts_detailed.py`: L1–196 (full)
- `Trader/tools/benchmarks/test_titans.py`: L1–112 (full)
- `Trader/tools/profile_memory.py`: L1–120
- `Trader/tools/benchmark_parallelization.py`: L1–120
- `Trader/tools/parallel_epoch_training.py`: L1–100
- `Trader/tools/ram_stress_verify.py`: L1–63 (full)
- `Trader/trader_env/lib/python3.10/site-packages/{jax-0.6.2,flax-0.10.7,optax-0.2.6,orbax_checkpoint-0.11.30,chex-0.1.90,mctx-0.0.5,numpy-1.26.4}.dist-info/METADATA`: L1–25 (headers via `head -n 25`)

### Grep-only (not read in full)
- `lore/notes_2026-05-23.md`, `lore/notes_2026-06-22.md`, `lore/notes_2026-06-23.md`, `lore/notes_2026-01-19.md`, `lore/notes_2026-02-17.md`, `lore/notes_2026-04-24.md`, `lore/notes_2026-05-12.md`, `lore/REBOOT_RESUME_2026-05-19.md`, `lore/PARALLELIZATION_STRATEGIES.md`
- `tasks/TASK_675_TECHNICAL_DEBT_AND_STABILITY.md`, `tasks/TASK_699_AR_ROLLOUT_SPEEDUP.md`, `tasks/TASK_699_imp_draft.md`, `tasks/TASK_795_CANDLE_LANG_BUILD.md`, `tasks/BUGHUNT_769_2026-05-23.md`, `tasks/CROSSVALIDATE_769_2026-05-23.md`, `tasks/TASK_150_COLAB_COMPATIBILITY.md`
- `tools/deploy/run_queue.sh`, `tools/safe_run.sh`, `tools/candle_lang/symbolic/l5_matrix_profile.py`, `diff_teacher/config.py`
- `trader_env/lib/python3.10/site-packages/{mctx/_src/policies.py,flax/core/tracers.py,flax/nnx/tracers.py,flax/training/checkpoints.py,orbax/checkpoint/_src/metadata/sharding.py}`

### Not read
- `mcts_trader/jax_agent/{factored_search.py,flow_matching.py,fast_generator.py,expert_buffer.py,observation_encoder.py,oracle_distillation.py,returns.py,cycle_balance.py,trm_encoder_v2.py,prediction/*,exploration/*,test_*.py}`
- `mcts_trader/env/*`, `mcts_trader/data/{segment_pool.py,bella_market.py,history.py,synthetic_market.py,database.py,fetcher.py,kraken_client.py,provider.py,stream.py,asset_aliases.py}`, `mcts_trader/training/{cli.py,config.py,setup.py,evaluator.py,env_factory.py,tree_search_setup.py}`
- `diff_teacher/{adversarial_training.py,agent_evaluator.py,curriculum_bridge.py,data_loader.py,encoder.py,flow_matching.py,optimal_solver.py,rainbow_loader.py,regret_curriculum.py,mamba/mamba_block.py,generation/generator.py,evaluation/*,skeleton/*}`
- `tools/benchmarks/{task768_*.py,test_titans_encoder.py,run_titans_smoke.sh}`, `tools/profile_training.py`, `tools/ckpt_gc.py`, `tools/benchmark_easy.py`, `tools/precompute_bella_predictions.py`, `tools/orchestration/*`, `tools/sweeps/*`, `tools/analysis/*`, `tools/DS24/*`, `tools/tests/*`
- `experiments/*`, `runs/*`, `docs/*`, `trader/*`, `fixtures/*`, `config/*`, `.env`, `.env-workstation`, `checkpoints/*`, `backups/*`, `logs/*`, `~/jepa-play/notes/scout/*` (pre-existing files not opened)
- Missing/pruned files referenced in docs: `train_easy.py`, `easy_trainer.py`, `bridge_trainer.py`, `train_manager.py`.
