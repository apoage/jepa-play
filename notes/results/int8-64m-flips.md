# The 8-bit export of the first finished 64M core: 65 of 7,959 development answers flip

**G10, development diagnostic only (1 January 2027).** The core is `l64m-infonce-0`: the scaled core of the `s64m`
preset (63,936,384 parameters), InfoNCE, seed 0, trained 40,000 steps at batch 128 on the ladder corpus of seed 0,
the last checkpoint. `experiments.quantized_drift` exports it to 8 bit with no tensor kept FP32 (64,628,466 bytes) and
compares the answers of the FP32 and the 8-bit model on the development split.

| Cell | Rows | Flips | Share | Top-1 FP32 → INT8 | Verdict by the written tolerance |
|---|---:|---:|---:|---|---|
| all of dev | 7,959 | 65 | 0.82 % | 51.5 → 51.6 | pass |
| level 1 | 63 | 1 | 1.59 % | 11.1 → 11.1 | pass |
| level 2 | 5,376 | 22 | 0.41 % | 60.4 → 60.4 | pass |
| level 3 | 2,520 | 42 | 1.67 % | 33.6 → 33.7 | pass |
| form 13 | 180 | 8 | 4.44 % | 32.2 → 30.6 | **drift** |
| form 17 | 21 | 1 | 4.76 % | 4.8 → 4.8 | **drift** |

The tolerance was written before the first run: a cell passes under 2 % flipped answers and a top-1 drop of at most
one point. Two of the 23 cells are over it, both small (180 and 21 rows); every cell of 380 rows or more is at
1.67 % or less. The script reports `DRIFT` for the checkpoint because of those two cells.

**Limits.** One seed, one arm, the development split; the cells are the corpus fields (level, form), not the
battery's. The top-1 is against the answers development names, in the space the core was trained in. This decides
nothing about any eval split and is not a gate: G10 asks the same question on the battery's cells once the 64M
batteries exist. **Provisional.**

What the harness supplied: the corpus, the teacher's targets of the fit, the export rule and the tolerance. Report:
[g10-l64m-infonce-0.int8.drift.json](int8-64m-l64m-infonce-0.dev.drift.json). Reproduce on RO02:
`python -m experiments.quantized_drift --corpus corpus/seed0 --checkpoint <ckpt_00040000.npz> --out <export.int8.npz>`.
