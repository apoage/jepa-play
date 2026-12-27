# J360–361 · An authored comparison can control timing

**The capacity gate passed.** The written FP32 circuit advanced and
inspected correctly on all 2,048 ordinary episodes, including 512 with
six distractors. Removing the previous-frame input from its comparison
gave zero successes. A short equality script tied the ordinary result
and beat the circuit on every deliberate partial match.

**All 512 partial matches fooled the circuit.** At delay two we copied
the first distractor and negated coordinates 14 through 31 to create the
second. This preserves the norm and the 14 coordinates used by the timing
comparison. The full frame changed. The circuit inspected one step early
in every case with a minimum top-two gap of 1.99936 across the stress
rollouts. A large decision margin cannot certify that the representation
contains enough information.

## Attribution

The architecture has the same 15,727 FP32 entries as the [previous
fits](echo-pairs.md). We wrote new weights directly and trained nothing.
The simulator sets the repeat convention, complementary sensor labels,
visible goal and packet rule. The cell sees only the current frame and
its state. At each step the largest of seven logits controls whether it
advances or inspects. No evaluator search, masking or timing marker.

* A flag sharply reduces side updates after the first frame. The side
  candidate uses the absolute differences between the first 15 coordinates
  of the current label and request. This partial comparison also has no
  guarantee on arbitrary labels.
* Fourteen states store a scaled approximation of the preceding label.
  Signed ReLU pairs compare the current coordinates with ten times the
  previous states. The timing candidate is tanh of 20 times the sum of
  absolute differences minus three. The disconnected control removes only
  those prior-state inputs.
* Advance receives four times the timing state. The two inspections
  receive opposite signs of the side state. The other logits are −5.
  The equality script remembers the side and compares full consecutive
  frames. The clock inspects on the fourth frame.

The result establishes an authored procedure on one request. It leaves
learning, reliable comparison outside this distribution, and autonomous
planning open. Next remove the written timing aggregation and action
readout and train those entries on sampled packet outcomes.

## Counts

Each normal column lists complete groups out of 128, then successful
episodes out of 512 in parentheses. Joint requires all 16 normal episodes
for each seed. Stress uses four extra episodes per seed.

| Policy | Delay 1 | Delay 2 | Delay 3 | Delay 6 | Joint | Stress |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Authored | 128 (512) | 128 (512) | 128 (512) | 128 (512) | 128 | 0 (0) |
| Disconnected | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 | 0 (0) |
| Equality | 128 (512) | 128 (512) | 128 (512) | 128 (512) | 128 | 128 (512) |
| Clock | 0 (0) | 128 (512) | 0 (0) | 0 (0) | 0 | 128 (512) |

| Policy | Normal calls | Early | Echo errors | Minimum gap | Stress calls | Stress early | Stress echo errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Authored | 10,240 | 0 | 0 | 1.99846 | 1,536 | 512 | 0 |
| Disconnected | 10,240 | 0 | 2,048 | 3.00004 | 2,048 | 0 | 512 |
| Equality | 10,240 | 0 | 0 | — | 2,048 | 0 | 0 |
| Clock | 7,680 | 1,024 | 512 | — | 2,048 | 0 | 0 |

The clock advanced past the first delay and stopped early at delays
three and six. It passed stress because the decision time was fixed.
Disconnected minimum stress gap was 3.00004. All 12,288 normal prefix
comparisons agreed. RO02 independently regenerated frames and checked
actions, packets and gaps across 10,240 records and 46,080 calls using
a NumPy implementation of the equations with margin tolerance 2e−5
absolute and default relative tolerance.

## Frozen protocol

Fresh seeds 360000–360127 crossed with both orders and goals. Delay six
appends three unit vectors from one RNG per seed offset by 1,000,000
before repeating the last frame. Required at least 116 groups at every
normal delay and jointly, a joint gain of at least 26 over disconnected,
perfect equality including stress and zero joint clock groups. Stress
performance of the circuit was diagnostic. No adjustments after scoring.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.echo_circuit_eval .data/j360/eval
```
