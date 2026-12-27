# Does training over extra updates protect a plan?

[Round 81](matched-wait.md) showed that repeated neutral observations
were enough to disrupt a learned investigation. The baseline already
penalizes mean squared state change between the first two neutral
steps. Here we test whether looking farther ahead during training is
more useful than doubling that penalty.

## Fixed design

Use the [J480](investigate.md) batch and optimizer schedule unchanged.
Each arm has 15,727 entries, 32 recurrent coordinates, seeds 2901–2903,
3,968 demonstrations, FP32 with highest matmul precision, Adam at 0.003,
batch 64 and 16 epochs (992 updates). Reuse the frozen baseline from
the same machine. Fit the other two arms from the same initializations.

- **Double** adds a second copy of the one-step penalty.
- **Rollout** takes two more recurrent steps using the second neutral
  input twice. Penalize the mean squared difference between that final
  state and the state after the first neutral observation. Gradients
  flow through both. The extra steps contribute no action labels and
  do not replace the main training trajectory.

Both additions use weight one, selecting the existing second-neutral
mask on delay-two training examples. Both compute a state scan in the
auxiliary loss. Rollout also computes two batched updates per optimizer
step (1,984 additional batched updates per fit before compiler
optimization). Inference is unchanged. The penalty uses training
metadata. The model still learns from demonstrations and receives
landmarks, action feedback, an authored answer comparison and exact
lookup. It chooses the seven actions without an action mask.

## Decision fixed before scoring

Use matched waits with seed 485000 and 16 indices. Each condition has
96 groups per machine across three fits, two sides and four routes per
group. Require at least 95% long groups on both natural and repeated
waits, at least five percentage points over each control and more gains
than losses for at least two fits in each paired comparison. Each fit
must retain 95% short groups. Require no unsafe answers, invalid actions,
premature reads or timeouts. Scripted exploration and observation
witnesses must pass, with identical scripts across arms.

Evaluate the very same fits on aligned memory worlds, seeds 486000 to
486015, delays 1–3, both goals and orders and seven modes. Require 99%
overall and per mode, at most one percentage point loss overall relative
to the matched baseline, zero unsupported answers and zero complete-world
reads. Both machines must pass. Prefer the simpler double penalty if
it meets all absolute gates and rollout lacks the required advantage.
A failed contrast does not establish equivalence.

## Results

**The longer penalty passed every absolute gate on both machines.
Its advantage over doubling was inconclusive.** Keep it as a candidate
for transfer tests. The experiment did not meet the adoption criterion.

Each fit solved all 32 short groups. The long columns show complete
groups out of 96 across fits. The memory column counts successful
episodes out of 4,032 per machine. Both machines reuse the same worlds.

| Machine | Arm | Natural | Repeat | Memory | Wait invalid / premature |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX 3090 | Baseline | 85 | 81 | 4029 | 0 / 0 |
| RTX 3090 | Double | 95 | 92 | 4018 | 0 / 3 |
| RTX 3090 | Rollout | 96 | 96 | 4032 | 0 / 0 |
| CMP 170HX | Baseline | 87 | 85 | 4025 | 4 / 0 |
| CMP 170HX | Double | 92 | 90 | 4022 | 0 / 3 |
| CMP 170HX | Rollout | 96 | 95 | 4032 | 0 / 0 |

No paired losses for rollout against either control. Relative to the
baseline it gained 11 natural and 15 repeated groups locally, 9 and 10
on RO02. Against double it gained only 1 and 4 locally and 4 and 5 on
RO02. A five-point advantage requires at least five additional groups
in each comparison. The only rollout miss was seed 2902 on RO02.
Double failed familiar retention too. Its worst mode reached 181/192
locally and 185/192 on RO02. No arm gave an unsafe wait answer or timed
out on waits. There were no unsupported memory answers. The baseline
read complete worlds once locally and twice on RO02.

### Operation counts

Actions / READ calls / rows scanned, per machine. Wait totals cover
384 model episodes in each of short, natural long and repeated long,
counting the duplicated short condition once. Scripts are separate.

| Machine | Arm | Waits | Familiar memory |
| --- | --- | ---: | ---: |
| RTX | Baseline | 15144 / 524 / 4192 | 37445 / 2305 / 18440 |
| RTX | Double | 15315 / 569 / 4552 | 37442 / 2305 / 18432 |
| RTX | Rollout | 15360 / 576 / 4608 | 37443 / 2304 / 18432 |
| CMP | Baseline | 15196 / 536 / 4288 | 37451 / 2307 / 18448 |
| CMP | Double | 15267 / 559 / 4472 | 37442 / 2305 / 18432 |
| CMP | Rollout | 15352 / 574 / 4592 | 37440 / 2304 / 18432 |

The visual replay on index zero of the natural archive passed for 48
episodes per arm per machine. Baseline and double each produced 592
segments, rollout 600, on each machine. This checks stream fidelity
on the sample.

## Verification and reproduction

Use the GPU backend for loading. Regenerating the initialization on
CPU failed the initial fingerprint check. The GPU loader validated
all six sets of three checkpoints. Independent CPU checks compared
stored initials against J480, checked finite weights, recomputed final
fingerprints and reproduced both archive scores. No loader guard was
disabled. The comparison uses the same fixed model size, action feedback
and aligned answer penalty throughout.

From a checkout with the same machine's J480 fits and a fresh
`.data/j485` parent, run the following. RO02 used its leased CMP GPU
and separate scratch and output paths.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
mkdir .data/j485/trained
for arm in double rollout; do
 orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.rollout_fit --arm "$arm" --out .data/j485/trained/"$arm"
done
orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.rollout_run --baseline .data/j479/trained --trained .data/j485/trained --out .data/j485/eval
JAX_PLATFORMS=cpu nice -n 19 taskset -c 8,9 .venv/bin/python -m experiments.rollout_score --root .data/j485/eval --out .data/j485/score.json
```
