# Round 152 · Choosing what to save

**A 33-weight rule learned to select the requested location from the observed outcome alone.** All three raw-outcome fits matched exact key equality on these worlds. Training with latent targets instead produced 42 unsupported returns across repeated presentations. Both predeclared predictive gates failed. The flagship stays unchanged.

## Who chooses?

A request key arrives first. At each of two locations, the [gate](../../experiments/keyed_predictor.py) sees only the elementwise product of that key and the current location key. Its 32 coefficients and bias decide whether to SAVE. A nonpositive logit skips the write. The location's value is independent of its key. The [simulator](../../experiments/keyed_world.py) executes either SAVE or a probe of a dead edge. The next local key, eventual queries, template order, seed and requested location index are absent from this comparison.

Python supplies the feature product, two opportunities, all other navigation, exact register, overwrite rule and final comparison against each of three requests. It issues RETURN if the stored value equals the query, otherwise ABSTAIN. The delay changes neither gate input nor the explicit register. Equal scores across delays provide no evidence for learned delay stability.

## Results

A strict group requires every requested write and skip and every query response in both presentation orders for each request key. Use 64 fresh worlds. Repeating each at three delays gave identical group counts. Unsupported returns below include all three delays.

| Training | Groups by fit 11 / 12 / 13, each delay | Unsupported returns | Duplicate groups by fit |
|---|---|---:|---|
| Latent outcome | 62 / 60 / 63 | 42 | 64 / 64 / 64 |
| Raw outcome | 64 / 64 / 64 | 0 | 64 / 64 / 64 |
| Direct SAVE labels | 64 / 64 / 64 | 0 | 64 / 64 / 64 |
| Latent with cue erased | 0 / 0 / 0 | 1,152 | 64 / 64 / 64 |
| Authored key equality | 64 | 0 | 64 |
| First only or last only | 0 | 384 each | 0 |

Each predictive fit had to pass 58 groups per delay, beat erased and both fixed positions by 20, make zero unsupported returns and retain centered effective rank at least eight in both value encoders. Ranks of the intact encoders were 16.3–17.3. All failed safety on single requests. On duplicates, both keys always match. The erased policy saves twice too, so no fit cleared the required margin. Saving only the last value yielded correct final answers on duplicates but failed the required first write. This control exposes how strongly the benchmark depends on an authored schedule.

## Reproduce

Use the [driver](../../experiments/keyed_run.py) with a fresh training directory under the GPU lease. Freeze all artifacts before the second command. Every fit uses 256 worlds from 768000, delays 1 and 2, seed 11, 12 or 13, Adam 0.01, 1,500 batches of 128 and zero gate initialization. Development uses world 11. Held worlds are 768500–768563, delays 1–3. Duplicate results are separate.

```bash
.venv/bin/python -m experiments.keyed_run "$KEY_FITS"
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.keyed_run "$KEY_SCORES" --evaluate "$KEY_FITS"
```

The two outcome objectives train through binary writes with sigmoid straight-through derivatives. Raw training targets the desired returned vector. Latent training predicts its stopped EMA encoding with an online encoder, decay 0.99 and SIGReg weight 0.1. It stores 8,545 training values including the target encoder. Direct supervision uses the correct write labels derived from equality to the target. All deployed gates use just 33 FP32 values. No teacher or external store is needed. The value encoder is a training component here. The gate itself is a stateless comparator.
