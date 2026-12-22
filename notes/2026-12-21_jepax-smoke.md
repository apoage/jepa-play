# jepax smoke on the 3090 (2026-12-21)

Environment: `.venv` (uv, Python 3.12), jax 0.12.2 + jax-cuda12-plugin 0.12.2, equinox 0.13.8, optax 0.2.9, grain 0.2.19. No PyTorch.
jepax commit 97964a9 (2026-05-05), cloned to `third_party/jepax` (gitignored). Only upstream use of torch is `torchvision.datasets` in
`jepax/data/dataset.py`; replaced by `tools/torchvision_shim/` (CIFAR10/CIFAR100/ImageFolder only, md5-checked download). Not tested on ImageFolder.

Results
- `pytest tests` in jepax: 39 passed, 40 s.
- Run 1 (stock `ijepa_test.yaml`, 2 epochs): crashed in the first linear probe, `dot_general ... (256,) and (192,)`. Cause: `eval.n_concat: 4`
  but the 2-layer `ijepa-test` encoder gives 3 intermediates. Upstream config bug. **Corrected 2026-12-22:** this note first said no training
  step had run. `train_ijepa.py` only probes after an epoch's training loop, so one epoch had been trained.
- Run 2 (`smoke/ijepa_smoke.yaml`: n_concat 2, 2 epochs, probe on 10k/5k samples): exit 0, 1:52 wall, max RSS 1.95 GB.
  CIFAR-10, ViT test size (dim 64, 2 layers), batch 32, fp32, 1562 steps/epoch. Avg loss 0.1274 (epoch 1, 76 s incl. compile) -> 0.0131 (epoch 2, 31.5 s, about 50 steps/s).
  Checkpoints written (`.eqx` + meta yaml). Peak VRAM not recorded.
- Probe top-1 (best head): 28.4% after epoch 1, 25.7% after epoch 2, on 10k train / 5k val samples. Run 1's probe after its first
  epoch (full 50k samples, so not comparable) gave 30.0% for the BN head. **There is no random-init baseline yet** (corrected 2026-12-22).

What this proves: the JAX stack trains, checkpoints and probes on this machine. What it does not: any learning. Loss fell 10x while probe accuracy
did not improve, which is what early collapse looks like, and also what a 2-layer model after 2 epochs looks like. Needs a real run
(ViT-Tiny, patch 4, 100+ epochs, same probe set every time, probe at epoch 0 recorded) before any conclusion.

Next: copy the config to `ijepa-ti` (192-dim), log probe at fixed sample counts, record peak VRAM (`jax.local_devices()[0].memory_stats()`), run with `--bfloat16`.
