# J370–371 · Initializing the memory gate helps unevenly

**Reliability failed. The flag comparison passed.** Two fits solved all
2,048 ordinary episodes. Fit 2502 solved 1,776 but completed only 38 of
128 joint groups, below the required 116. It inspected on time and chose
the wrong side 272 times. The random baseline and the structured control
without the flag input completed zero groups in every fit. These are three
paired training seeds. They do not establish reliability across runs.

The [previous probe](latch-probe.md) found a strong initial cue that
became difficult to read at the echo. We changed two initial numbers
in the [same training recipe](echo-latch.md). The side update starts with
bias +4 and weight −8 on the started flag. This puts about 98% weight
on the candidate initially and about 2% after the flag turns on. Both
numbers remain trainable. The flag, frame store and partial comparisons
are still written. The model learns how to use them from packet outcomes.
The simulator sets the repeat rule and defines useful actions. The cell
makes each seven-way decision without action masks or runtime search.

Park this single-request recipe. The trained controller still lacks a
demonstrated way to replace the first cue when another request arrives.
Next test a recurrent update that reopens memory using the previous
decision inside the cell. Keep a continuous-state baseline and an external
reset as a diagnostic. Report written behavior separately from learning.

## Paired results

Each delay lists complete groups out of 128 and individual successes
out of 512 in parentheses. A group requires all four label order and
goal combinations. Joint requires all 16 normal episodes per seed.
Collapsed rows have identical counts per fit.

| Policy | 1 | 2 | 3 | 6 | Joint |
| --- | ---: | ---: | ---: | ---: | ---: |
| Structured 2501 | 128 (512) | 128 (512) | 128 (512) | 128 (512) | 128 |
| Structured 2502 | 96 (448) | 92 (440) | 99 (454) | 88 (434) | 38 |
| Structured 2503 | 128 (512) | 128 (512) | 128 (512) | 128 (512) | 128 |
| Structured without flag input | 0 (256) | 0 (256) | 0 (256) | 0 (256) | 0 |
| Random, both arms | 0 (256) | 0 (256) | 0 (256) | 0 (256) | 0 |
| All untrained controls | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 |
| Written J360 and equality, each | 128 (512) | 128 (512) | 128 (512) | 128 (512) | 128 |
| Fourth-frame clock | 0 (0) | 128 (512) | 0 (0) | 0 (0) | 0 |

All trained fits made 10,240 ordinary calls each. Every ordinary error
was a wrong inspection, including 1,024 per random or disconnected fit.
Written and equality each used 10,240 calls. Each untrained control
exited early 2,048 times in 2,048 calls. The clock used 7,680 calls,
advanced past 512 echoes and stopped early 1,024 times.

**Stress remained unsolved.** All neural policies exited early on all
512 deliberate partial matches. Each trained fit and J360 used 1,536
calls, each untrained fit 512. Equality and clock passed all 512 with
2,048 calls each because equality uses the entire frame and stress has
fixed delay two. Stress was diagnostic for the neural policies.

Minimum top-two gaps across calls, ordinary / stress. Initial minima
apply to both arms at each initialization. Written J360 had 1.998456 /
1.999364. The small gap for 2502 warrants caution about precision.

| Initialization and seed | Connected | Without flag input | Initial |
| --- | ---: | ---: | ---: |
| Structured 2501 | .009843 / .009882 | .011479 / .029182 | .016420 / .016420 |
| Structured 2502 | .000001 / .000051 | .026472 / .028959 | .011272 / .011272 |
| Structured 2503 | .147283 / .147317 | .022274 / .022496 | .000032 / .000032 |
| Random 2501 | .013121 / .030237 | .014636 / .031061 | .018960 / .018960 |
| Random 2502 | .028177 / .030330 | .030122 / .031600 | .011647 / .011647 |
| Random 2503 | .023996 / .024252 | .024605 / .024854 | .003539 / .003539 |

## Protocol

15,727 FP32 entries at highest matmul precision. Both new arms used
J366 initialization with only vector entries 291 and 292 replaced.
All 293 slots remained trainable, one ineffective when the flag input
to the side gate was disconnected. That control still sees the flag
in the readout. J366 checkpoints provided the original random baseline.
The data hash, counts and schedule matched. Training used seeds
354000–355023, delays one and three, 8,192 episodes, 20,275 sampled
actions, Adam 0.003, batch 64, 16 epochs, 2,048 updates per fit.
No rebalancing, expert actions or fit selection.

Test seeds 370000–370127 followed [J361](echo-circuit.md). Each structured
connected fit needed 116 groups per delay and jointly, plus 26 joint
groups over both its untrained version and trained random counterpart.
The written circuit needed 116 jointly, equality perfect including stress,
and clock zero jointly. The secondary test required 26 joint groups
over the trained structured disconnected control for every fit. Gains
were 128, 38 and 128 against each comparator.

Both evaluations preserved fingerprints and passed 46,080 normal prefix
comparisons each. RO02 independently checked 76,800 synthetic records
and 239,616 calls including terminal errors and both gates, without
rerunning inference.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
orch-res run gpu -- .venv/bin/python -m experiments.gate_start fit .data/j370/first
orch-res run gpu -- .venv/bin/python -m experiments.gate_start_eval .data/j370/first .data/j365/first .data/j370/eval
```
