# J362–364 · Learning when to inspect with a written comparison

**Every connected fit passed.** Given a circuit that compares consecutive
frames and holds the requested side, training 260 entries from random
initialization produced 2,048/2,048 successful ordinary episodes per fit.
This includes 512 each at delays two and six, both absent from training.
All three matched fits without the previous-frame input to the comparison
solved zero episodes. So did all six untrained controls.

**Every connected fit failed all 512 partial matches.** Each inspected
early even though the full frame had changed. The smallest top-two gap
over those rollouts exceeded 3.86 for every fit. Learning to use a feature
also carried forward its blind spot.

## What was learned

We kept the [J360 circuit](echo-circuit.md) at 15,727 FP32 entries.
The frame store, signed differences over 14 coordinates, comparison of
the first 15 label coordinates, started flag and side latch were written
and frozen. We replaced the timing candidate's 28 comparison coefficients
and bias, plus all 231 output weights and biases. Only these 260 entries
were optimized. Some output weights connect to permanently zero states.
The entry count is an optimizer budget, not a count of active features.

The simulator supplies a request, exact repeats and a packet for useful
actions. The cell chooses the largest of seven logits on each frame.
Training predicts packet presence for the action actually sampled.
No expert actions or runtime search. The disconnection removes only
the prior-state inputs to the temporal comparison. This result supports
using an engineered comparison. It leaves discovering that operation,
retaining a side without a written latch and handling several requests
in one run open. Next remove the written side update while retaining
the comparison and packet objective.

## Fresh closed-loop results

Each group requires all four label order and goal combinations at a delay.
Joint requires all 16 normal episodes per seed. Each normal column gives
groups out of 128. Stress gives individual successes out of 512. Identical
rows are reported per fit, including the untrained disconnected controls.

| Policy | 1 | 2 | 3 | 6 | Joint | Stress |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Connected 2501, 2502, 2503 each | 128 | 128 | 128 | 128 | 128 | 0 |
| Disconnected 2501, 2502, 2503 each | 0 | 0 | 0 | 0 | 0 | 0 |
| Initial connected, each | 0 | 0 | 0 | 0 | 0 | 0 |
| Initial disconnected, each | 0 | 0 | 0 | 0 | 0 | 0 |
| Written J360 | 128 | 128 | 128 | 128 | 128 | 0 |
| Full equality script | 128 | 128 | 128 | 128 | 128 | 512 |
| Fourth-frame clock | 0 | 128 | 0 | 0 | 0 | 512 |

The clock succeeds on stress because that test always uses delay two.
Stress negates distractor coordinates 14–31 while leaving the first 14
unchanged. It was diagnostic and excluded from the ordinary gate.

| Per policy | Normal successes | Calls | Early | Echo errors | Stress calls | Stress early | Stress echo errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Connected or written | 2,048 | 10,240 | 0 | 0 | 1,536 | 512 | 0 |
| Disconnected | 0 | 10,240 | 0 | 2,048 | 2,048 | 0 | 512 |
| Either initial | 0 | 2,048 | 2,048 | 0 | 512 | 512 | 0 |
| Full equality | 2,048 | 10,240 | 0 | 0 | 2,048 | 0 | 0 |
| Clock | 512 | 7,680 | 1,024 | 512 | 2,048 | 0 | 0 |

Minimum top-two gaps across calls, rounded to five decimals. Both initial
arms have identical minima. Disconnected and initial fits had the
same minimum at all four delays.

| Fit | Connected normal | Connected stress | Disconnected normal and stress | Initial normal and stress |
| --- | ---: | ---: | ---: | ---: |
| 2501 | 3.88459 | 3.88459 | 3.31357 | 0.00001 |
| 2502 | 3.86234 | 3.86234 | 3.25069 | 0.00629 |
| 2503 | 3.88466 | 3.88466 | 3.26895 | 0.01875 |

Written minima were 1.99846 normal and 1.99936 stress. All 46,080 normal
shared-prefix comparisons agreed. Frozen fingerprints stayed unchanged.
RO02 independently checked coverage, actions against the packet rule,
termination, margins from records and gate arithmetic on 38,400 traces
and 121,344 calls. It did not rerun inference.

## Protocol and reproduction

The training hash and counts matched [J355](echo-timing.md), including
8,192 episodes, 20,275 executed actions and delays one and three on seeds
354000–355023. Each fit used NumPy default_rng with its fit seed, normal
standard deviation 0.05, identical across the two arms. Adam 0.003,
batch 64, 16 epochs, 2,048 updates, highest matmul precision. Final epoch
mean minibatch BCE was 0.02272, 0.02212 and 0.02328 connected against
0.34130, 0.34195 and 0.34193 disconnected in fit order.

Fresh seeds 362000–362127 used the J361 protocol. Each connected fit
needed at least 116 groups at each normal delay and jointly, plus at
least 26 joint groups over each matched trained disconnected and initial
connected control. Full equality had to be perfect including stress,
clock zero jointly and J360 at least 116 jointly. No fit selection.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
orch-res run gpu -- .venv/bin/python -m experiments.echo_plastic_fit fit .data/j362/first
orch-res run gpu -- .venv/bin/python -m experiments.echo_plastic_eval .data/j362/first .data/j362/eval
```
