# J206-bin-witness: Do J204 silent errors admit an alternative valid trajectory?

**Overall ambiguity evidence gate:** FAIL

A silent error is an accepted plan that missed the original [J204](reply-check.md) goal. For each seed we required matches on at least 95% of honest hidden plans, and on at least 10% of silent errors after an eight-bin shift, with more matches than when flipping all four actions. The 64-bin shift was descriptive.

Fixed `32x32` grid inside observed start bin square (`offset = (i + 0.5) / 32`, `bin_width = 2*pi/256`, `margin = 1e-7` rad inside goal bin boundaries, exact float64 J183 dynamics). Witness search sees only observed four bins and plan ID (no clean values, hidden IDs, or truth).

## reply-check.json (SHA-256: `c4369dae9473e65b...`, gate: FAIL)

| Seed | Honest Hidden | shift_8 Silent Chosen | shift_8 Silent Flipped | shift_64 Silent Chosen | Gate |
|---:|---:|---:|---:|---:|:---:|
| 229 | 512/512 (100.0%) | 16/84 (19.0%) | 0/84 (0.0%) | 0/2 (0.0%) | PASS |
| 230 | 512/512 (100.0%) | 11/71 (15.5%) | 0/71 (0.0%) | 0/1 (0.0%) | PASS |
| 231 | 512/512 (100.0%) | 5/83 (6.0%) | 0/83 (0.0%) | 0/0 (n/a) | FAIL |

## reply-check-repeat.json (SHA-256: `c4369dae9473e65b...`, gate: FAIL)

| Seed | Honest Hidden | shift_8 Silent Chosen | shift_8 Silent Flipped | shift_64 Silent Chosen | Gate |
|---:|---:|---:|---:|---:|:---:|
| 229 | 512/512 (100.0%) | 16/84 (19.0%) | 0/84 (0.0%) | 0/2 (0.0%) | PASS |
| 230 | 512/512 (100.0%) | 11/71 (15.5%) | 0/71 (0.0%) | 0/1 (0.0%) | PASS |
| 231 | 512/512 (100.0%) | 5/83 (6.0%) | 0/83 (0.0%) | 0/0 (n/a) | FAIL |

## Caveats
- A witness constructs one possible honest observation at the same four relevant tokens; it does not imply equal probabilities or impossibility of detection.
- No witness on the 32x32 grid is inconclusive (not proof of impossibility).
- Both J204 files are validated separately and never pooled in gates.
