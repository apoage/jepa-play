# Round 126 · Retaining a prediction through unrelated observations

**The 16,094-entry predictor trained with short repeats chose correctly in 192/192 long-delay groups on each GPU.** Its original counterpart reached 182/192. This rules out a benefit limited to exact repeats in this task. It does not show general distraction resistance.

## Frozen comparison

Use the [round 124](wait-training.md) augmented checkpoint and the [round 120](predictive-scaling.md) width-38 and width-112 checkpoints from 128 training worlds. No further updates. Both the CMP 170HX and RTX 3090 evaluations ran on the remote station under separate leases with their respective earlier checkpoints. Fits 11–13, FP32 highest, 668000–668031, both layouts, both orders and goals, base delays 1 and 3. Strict groups repeat the same worlds across conditions and fits.

Append eight active independent unit vectors only to delay-three inputs. Initialize NumPy default_rng with 10000000 plus the world seed for each row so layout and order receive the same sequence. There were 256 distinct added vectors. The short delay received masked padding. Checks confirmed unchanged prefixes, targets and labels, and unchanged short-delay predictions and logits within numerical tolerance. The simulator still supplies the approach and the possible actions. The goal comparison is external. No teacher or external store runs.

| Predictor | Base choice /192 | Extended choice /192 | Extended match /192 | Extended supervised choice /192 |
|---|---:|---:|---:|---:|
| Original 16K | 192 | 182 | 173 | 131 |
| Augmented 16K | 192 | 192 | 187 | 153 |
| Original 64K | 192 | 188 | 188 | 43 |

The table shows delay three only. Totals were identical across devices. The supervised column uses the matching width and training curriculum. Both augmented 16K and original 64K passed the full predictive gate across both delays. Original 16K failed the extended gate. The augmented model gained ten extended choices against the required eight and lost zero of 384 base choices across both delays, below the allowed loss of three. A perfect choice count still coexists with five strict matching failures. Keep this model as a compact integration candidate.

## Reproduction

Use a fresh output directory under a GPU lease with the matching earlier grids.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest python -m experiments.novel_wait --grid .data/scaling --augmented .data/augmented-wait/augmented --root .data/novel-wait
```
