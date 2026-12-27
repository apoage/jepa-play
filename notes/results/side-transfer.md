# Does a branch edit transfer across tasks?

The [constant-offset test](action-bias.md) found inspection errors that
a fixed adjustment could not resolve for one seed. Test whether a change
to the recurrent state transfers across two tasks that require opposite
actions for the same preview match.

## Protocol fixed before scoring

Freeze all six [opposite-first controllers](reverse-imitation.md). Use
FP32 and highest matmul precision. In direct revision cases the desired
first branch is opposite the matching preview. In offline complete
memory cases it is the matching preview. Use seed 509000 with 32
revision indices and memory seeds 510000–510031 with goal zero.
Test delays one and two and both sides. Donors use the same index
and delay with 2,000 added to the relevant seed.

Run from each controller's learned initial state. Require two inspections
of edge zero in revision and three in memory, which has an extra start
observation. Edit the 32-value state just before the first neutral
observation. Keep the receiver's environment and feedback unchanged.
The donor difference is the state for the other matching side minus
the state for the receiver's matching side.

Compare addition and subtraction of this difference from donors of
the same task or the other task. Also run intact, add a donor state
minus itself, and reset to the initial state. Do not clip. Require
one edge-zero inspection per neutral observation and a SAVE at the
revision fork. Record the first branch proposal without executing it.
Count failed prefixes, donor failures and deviations against success.
Check that matching post-preview observations agree across sides.

## Decision

For each fit, receiver task and delay require at least 95% original
choices intact and under the zero edit, plus at least 95% flips with
same-task addition. Across tasks, addition predicts a flip if the
difference represents the matching side. Subtraction predicts a flip
if it represents the physical action. Require one sign to flip at least
90% with a 20 percentage point advantage over the other sign in every
cell on both devices. Otherwise leave the interpretation unresolved.

Python supplies the paired histories, edit direction, intervention
time and stopping rule. A hand-written register suffices. Development
controls storing either bit gave their respective predicted verdicts.
This is a test of state reuse. It cannot show that the model chooses
to edit itself or that it completes the task after the edit.

## Results

**Both interpretations remain unresolved.** All fits passed the
prerequisites. Adding a within-task difference flipped 766/768 proposals
on RTX and 765/768 on CMP. Adding a difference from the other task
flipped 413/768 and 419/768. Subtracting it flipped 44/768 and 42/768.
The stronger sign is consistent with the preview hypothesis in aggregate
but falls short of its transfer criterion.

| Receiver | Device | Intact original | Zero original | Within + flip | Within − flip | Cross + flip | Cross − flip | Reset original |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Revision | RTX | 384 | 384 | 383 | 41 | 236 | 41 | 165 |
| Memory | RTX | 384 | 384 | 383 | 0 | 177 | 3 | 21 |
| Revision | CMP | 384 | 384 | 382 | 51 | 245 | 39 | 165 |
| Memory | CMP | 384 | 384 | 383 | 0 | 174 | 3 | 26 |

Each entry counts 384 opportunities. Each individual decision gate
uses 64 trials per fit, task and delay. The two devices share seeds.
A failed flip can reflect a different operation earlier in the path.
For example, the RTX memory-to-revision subtraction produced 41 flips,
248 original proposals and 95 other outcomes. Reset often disrupted
the path itself. These are causal interventions on a supervised state,
with no evidence that the controller can construct an edit on its own.

The separate controls confirm the assay can distinguish the two
idealized encodings. Real controllers could encode both variables or
use different coordinates, scales or timing. Preserve the existing
state interface and leave cross-task editing out of the live model.

## Reproduce

Use the matching J500 checkpoints from each machine. The CMP repeat
used the remote wrapper and exp. Both use the same command-line arguments
with machine-local input and output directories.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.side_eval --fit .data/j500/reverse --out .data/j509/audit
```
