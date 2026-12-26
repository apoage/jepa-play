# J330–331 · A written plan update helps learning but leaves unsafe decisions

**Acquisition passed. Fresh live control and repeated revision failed.**
The transfer arm completed 426 of 576 fresh groups, compared with 24
for aligned and 183 for the sign-reversed sham. That clears both
relative thresholds. All three transfer fits still made unsupported
answers, including on familiar delays with new identities. Do not
promote these weights into the working core.

## Fresh live control

Each delay column reports groups out of 32. The two numbers in a delay
pair count neutral observations before and after the query. The last two
pairs extend one delay beyond training. Each fit attempted 4,608 episodes.

| Transfer fit | 1,1 | 1,2 | 2,1 | 2,2 | 1,3 | 3,1 | Unsupported answers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2501 | 25 | 25 | 24 | 22 | 24 | 12 | 70 |
| 2502 | 31 | 28 | 31 | 29 | 27 | 29 | 44 |
| 2503 | 24 | 26 | 22 | 17 | 21 | 9 | 148 |

| Initialization | Groups by fit | Total | Unsupported answers | Read count errors |
| --- | --- | ---: | ---: | ---: |
| Aligned | 0, 0, 24 | 24 | 2,876 | 207 |
| Transfer | 132, 175, 119 | 426 | 262 | 180 |
| Sham | 94, 0, 89 | 183 | 598 | 902 |

Each row covers 13,824 episodes. Transfer won 405 paired groups and lost
3 against aligned. It won 266 and lost 23 against sham. The script passed
192/192 groups and keeping the initial choice passed none. These gains
measure the effect of initialization in three paired fits. The sham can
adapt during training, so its score cannot identify which circuitry the
trained controller ultimately uses.

## Supplied evidence on separate fresh identities

Each cell gives complete groups out of 128, first for the final fork,
then for every action through the fork. The last column counts individual
second READ choices out of 1,024 double sequences.

| Transfer fit | Single | Extra delay | Double | Second READ |
| --- | ---: | ---: | ---: | ---: |
| 2501 | 128 / 126 | 122 / 109 | 124 / 37 | 586 |
| 2502 | 128 / 128 | 128 / 116 | 128 / 119 | 1,000 |
| 2503 | 117 / 117 | 93 / 87 | 9 / 0 | 216 |

Only 2502 cleared all three exact thresholds. Fit 2501 often used evidence
the harness delivered even when the policy skipped the required read.
The [supplied protocol](two-updates.md) inserts the second query and reply
at the same visible key. It cannot establish independent investigation.
For the next decision, distinguish failure to seek evidence from failure
to use it in live control. Keep the same frozen weights and inspect the
earliest divergence before changing training.

## Acquisition on training identities

None of the nine starting policies completed a group. After fitting,
the transferred operation passed every training group. The advantage
over the sham came entirely from fit 2502.

| Initialization | 2501 | 2502 | 2503 | Total of 384 | Unsupported answers | Read count errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned | 0 | 0 | 74 | 74 | 1,917 | 0 |
| Transfer | 128 | 128 | 128 | 384 | 0 | 0 |
| Sham | 128 | 0 | 128 | 256 | 0 | 512 |

Transfer gained 310 groups against aligned and 128 against sham, with
no paired losses. Read count errors sum absolute deviations from the
required count. A correct count alone does not establish a useful read.
The script passed all 128 groups and keeping the initial choice passed
none. Script outcomes repeat across arms. Each fit attempted 3,072
episodes on these identities.
## Question and attribution

[J327](authored-revision.md) showed that a written controller could
choose a branch, read and stop. Here only the plan update is supplied.
The [initializer](../../experiments/plan_transplant.py) copies six hidden
rows (66, 67, 69, 71, 72, 77) and three recurrent coordinates (1, 2, 3).
This assigns 1,203 entries, 86 nonzero. The copied circuit detects the
second preview and matching replies, and can reverse a stored sign.
The sham differs from transfer in a single sign, changing the reply
trigger from +48 to −48. It preserves preview timing and weight norms.
Aligned uses the original J314 initialization. All action heads start
identically within a fit seed.

Each controller has 15,727 FP32 entries including 7,104 frozen
comparison entries. The other 8,623 are trainable in all arms. The
copied gates are sharp and may have very small gradients. Success
would show that learning around an authored operation is possible.
It would not show the update itself was learned. The simulator still
supplies landmarks, reply flags, exact lookup, cursor and action space.

## Acquisition screen

The [runner](../../experiments/transplant_run.py) first checks all nine
initial policies on the demonstrations. Exact action match on a causal
scan requires the entire prescribed path. The first divergence is
already a failure. Any complete group at initialization cancels training.
After training the [scorer](../../experiments/transplant_score.py)
requires successful live rollouts with exact action sequences. A group
covers two orders, two goals and six memory modes. The correct branch
is order XOR goal XOR flip. Missing evidence requires refusal.

Training repeats J314 on 3,072 demonstrations from seeds 313000–313031,
crossing delays 1 and 2 before and after the query. Fit seeds 2501–2503
use paired shuffles and 768 Adam updates (16 epochs, batch 64, learning
rate 0.003) on masked action cross-entropy alone. Before scoring we added
a common projection of the initial state to [−1, 1] after each update.
The transplanted state starts on the boundary and the cell requires
that range. We refit all arms. Historical defaults remain unchanged.

Require ≥29/32 exact groups at each familiar delay pair for every transfer
fit, zero unsupported answers and a pooled gain of ≥77/384 groups over
each control. Script must be perfect and keeping the initial choice must
pass zero complete groups. Only if acquisition passes, test fresh seeds
330100–330131 at six delay pairs with a gain of ≥116/576 and the same
per-fit requirements. Also require ≥116/128 exact supplied groups for
each fit in each of single, length and double on 330200–330231.
Identities repeat across arms, delay pairs and fits.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.transplant_run fit .data/j331/first
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.transplant_run evaluate .data/j331/first
```

Choose a new run directory. Evaluation exits 1 on a failed acquisition gate.

Use the same CUDA backend for both phases. CPU regeneration of the
starting parameters failed the first fingerprint check before any live
evaluation. CUDA evaluation retains all checkpoint checks. The aligned
refit matched J314's batch and all three initial fingerprints. All three
final fingerprints differed. Maximum absolute entry differences by fit
were 0.142, 8.34 × 10⁻⁷ and 0.0295. These comparisons do not isolate
the cause. All primary comparisons use the new matched fits.

After passing acquisition, run the [fresh evaluation](../../experiments/transplant_fresh.py)
once on the same checkpoints.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.transplant_fresh .data/j331/first
```

Independent RO02 CPU replay matched the group counts, paired differences
and reported unsupported totals on 55,296 acquisition and 82,944 fresh
live records including scripts. It also checked the supplied sequences
using J326. Replay checks recorded actions and outcomes without rerunning
neural inference. A CUDA timing warning during evaluation precludes timing
claims. No timing criterion was used.
