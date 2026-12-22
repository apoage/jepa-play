# JAX vs PyTorch vs Rust (candle, burn) for a small-model research repo: what was measured

Collected 2026-12-21 from public sources (web search, abstracts and READMEs only, **none re-run here**). Treat every number as the source's, not ours.

## JAX vs PyTorch on GPU
- hengyuan-hu/jax-vs-pytorch, RTX 4090, transformer (8 layers), tokens/s units as the repo reports: fp32 torch 672, torch.compile 736, JAX 797 (JAX +8% over compile). bf16: torch.compile 1273; no JAX bf16 run ("not as easy to write").
- Google Vertex AI ViT report (L16..G14, 8xA100, CIFAR-10): JAX on 8xA100 cost 23% less per epoch than PyTorch; **confounded**: different code bases (HF/timm + Lightning vs big_vision) and input pipelines.
- Brazilian conference paper (Tesla T4, ViT-Base MHA block only, bs 128): JAX 3985 samples/s, torch.compile 3663, eager 3450. Its JAX VRAM reading (0-54 MB) is an XLA preallocation artefact, so **no VRAM comparison can be taken from it**.
- LucasTakanori/jax-pytorch-h100-benchmark: JAX ViT-Base crashes on H100 with XLA autotune on; with it off, ViT inference ran at 0.56x PyTorch. Different GPU, different XLA flags, so not transferable to a 3090 without testing.
- tensorrigs.com table (JAX +2..6% on ResNet/BERT/ViT): the page itself says the figures are illustrative estimates, not measurements. Ignored.
- Net: on one NVIDIA GPU with torch.compile the gap is roughly 0-20%, direction depends on the model. No source supports a large JAX advantage in speed or memory on a 3090.

## Rust (candle, burn) as a *training* backend
- arXiv 2609.25008 "Training a Language Model End-to-End in Rust": 5 Candle defects (fused kernels silently producing no gradient), 3 Burn defects (backward at ~3% of theoretical matmul throughput). Author's estimate (not a measurement): tuned PyTorch is 10-15x faster on the same hardware. Run cost $164, 54.6 h.
- burn issue #4598: YOLOX-nano training loop 36.5x slower than PyTorch (1240 ms vs 34 ms per step), backward 75% of step time.
- Burn 0.22 (Oct 2026, RTX 4050 laptop): CNN step 1.8x faster, peak memory -49%; transformer step only 1.04x faster. Candle backend removed from Burn.
- Inference is a different story: a rust4ai.com blog (unverified) has Candle/Burn at ~1/3 of PyTorch's memory on inference.

## What exists in JAX for this project
- sugolov/jepax: I-JEPA in JAX/Equinox, 1-to-1 configs with the PyTorch original, IJEPA-B 300 epochs on 8xA100. LeJEPA, V-JEPA and benchmarks vs PyTorch listed as TODO.
- ecntu/min-lejepa (LeJEPA on mnist1d), kenanmajewski/dive-into-lejepa (JAX/Equinox, SIGReg vs VCReg vs no-reg), SauravMaheshkar/jepa-jax (3 commits).
- Official LeJEPA code is PyTorch.
- Trader has an mctx-based MuZero search, JAX only (see 2026-12-21_trader-tooling-scout.md).
