# J365–367 · Correct timing, constant side

**Both criteria failed.** Each of the six fits advanced until the echo
and chose inspection 2 on every ordinary episode. Each got 1,024/2,048
right and zero complete groups. Removing the started flag from the side
update produced the same decisions. Matching choices cannot establish
that the recurrent states or scores were equivalent.

The [previous round](echo-plastic.md) retained a written side update
and learned timing and readout. Here we also learned the candidate and
gate for that update. The earlier success did not carry over to this
training recipe. The controller might still preserve a weaker cue in its
state or scores. Check whether a fixed decision threshold can recover
the correct side on fresh cases before adding capacity.

## Frozen protocol

We used 15,727 FP32 entries with highest matmul precision. In addition
to the previous 260 trainable slots we randomized and trained 30 cue
coefficients, their bias, a gate weight and a gate bias. Each seed used
one NumPy default_rng normal draw of 293 values with standard deviation
0.05. Its first 260 match the corresponding J362 initialization. The
disconnected arm zeros only the input from the started flag to the side
gate, making one trainable slot ineffective. Both arms still receive
the written temporal comparison, frame storage and signed cue features.
The started flag remains available to both readouts.

The training hash and counts matched [J355](echo-timing.md). Seeds
354000–355023 gave 8,192 episodes with delays one and three and 20,275
executed actions. We predicted packet presence for sampled actions
using Adam at 0.003, batch 64, 16 epochs, 2,048 updates per fit. Final
epoch mean minibatch BCE for fits 2501, 2502, 2503 was 0.04110, 0.04066,
0.04173 connected and 0.04112, 0.04068, 0.04175 disconnected.

Fresh seeds 365000–365127 used the [J361 simulator](echo-circuit.md).
The simulator defines a packet as useful and supplies complementary
labels, a request and the repeat convention. The model picks an unmasked
seven-way action on each visible frame. No teacher actions or search.
All four order and goal combinations must succeed for a delay group.
Joint groups require all 16 normal episodes for the seed.

* Absolute required each connected fit to reach 116/128 groups at every
  delay and jointly, gaining at least 26 joint groups over its initial
  weights. The written circuit needed 116 jointly, the equality script
  perfect including stress and the clock zero jointly.
* Relative required each connected fit to gain at least 26 joint groups
  over its matched trained disconnected control. All gains were zero.

## Results

Columns show ordinary successes out of 512, then joint groups out of 128
and stress successes out of 512. Identical counts are per fit.

| Policy | 1 | 2 | 3 | 6 | Joint | Stress |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Connected 2501–2503 each | 256 | 256 | 256 | 256 | 0 | 0 |
| Disconnected 2501–2503 each | 256 | 256 | 256 | 256 | 0 | 0 |
| Both initial arms, each fit | 0 | 0 | 0 | 0 | 0 | 0 |
| Written J360 | 512 | 512 | 512 | 512 | 128 | 0 |
| Full equality | 512 | 512 | 512 | 512 | 128 | 512 |
| Fourth-frame clock | 0 | 512 | 0 | 0 | 0 | 512 |

All six fits and all initial controls scored zero complete groups at
every delay. Written and equality passed 128 at each delay. The clock
passed 128 only at delay two. Stress deliberately changes coordinates
outside the temporal comparison. All neural policies exited early on all
stress cases. The clock succeeds because stress always has delay two.

| Per policy | Ordinary calls | Early | Echo advances | Wrong side | Other echo errors | Stress calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Either trained arm | 10,240 | 0 | 0 | 1,024 | 0 | 1,536 |
| Either initial arm | 2,048 | 2,048 | 0 | 0 | 0 | 512 |
| Written J360 | 10,240 | 0 | 0 | 0 | 0 | 1,536 |
| Full equality | 10,240 | 0 | 0 | 0 | 0 | 2,048 |
| Clock | 7,680 | 1,024 | 512 | 0 | 0 | 2,048 |

Minimum top-two gaps across calls, ordinary / stress.

| Seed | Connected | Disconnected | Initial either |
| --- | ---: | ---: | ---: |
| 2501 | 0.02676 / 0.02659 | 0.02798 / 0.02780 | 0.02172 / 0.02172 |
| 2502 | 0.03161 / 0.03840 | 0.03369 / 0.03972 | 0.00929 / 0.00929 |
| 2503 | 0.03769 / 0.03647 | 0.03834 / 0.03713 | 0.00164 / 0.00164 |

Written minima were 1.99846 / 1.99936. Frozen fingerprints stayed
unchanged and all 46,080 normal prefix checks agreed. RO02 independently
checked 38,400 records and 119,808 calls, including both gates and error
categories. This was record replay without independent model execution.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
orch-res run gpu -- .venv/bin/python -m experiments.echo_latch_fit fit .data/j365/first
orch-res run gpu -- .venv/bin/python -m experiments.echo_latch_eval .data/j365/first .data/j365/eval
```
