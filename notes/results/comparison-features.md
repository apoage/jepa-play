# J273 · A fixed comparison helps a small controller learn when to stop

**Adopt the aligned comparison as scaffolding.** In all three fits the
controller solved every training and fresh pair, including all 96 fresh
four-edge graphs under both goal assignments and with each goal link removed.
After a successful return, resetting its recurrent state to the initial state
cut return-challenge pair accuracy from 100% to 0% in each block. This
demonstrates dependence on retained state. It does not identify what was
stored or prove the emergence of general search.

[Earlier fits](first-divergence.md) often walked past the goal. The new
controller receives the same current and goal vectors. Its first layer
contains 32 coordinate differences and their negatives, followed by ReLU.
Those 64 rows and biases stay fixed. They supply no threshold, goal flag,
branch rule or action label. The remaining 8,590 parameters learn from
scripted demonstrations. All arms deploy 15,694 FP32 parameters. The
scrambled control keeps the same 7,104 frozen entries but shifts the goal
coordinates by one. Ordinary Glorot learns all entries.

| Fit seed | Direct pairs, ordinary | Direct pairs, scrambled | Direct pairs, aligned | Both transfer goals, ordinary | Both transfer goals, scrambled | Both transfer goals, aligned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1801 | 12/64 | 8/64 | 64/64 | 0/32 | 6/32 | 32/32 |
| 1802 | 14/64 | 4/64 | 64/64 | 0/32 | 0/32 | 32/32 |
| 1803 | 17/64 | 5/64 | 64/64 | 0/32 | 0/32 | 32/32 |

## What the pilot establishes

The cell issues one operation per call from its restricted observation and
state. The environment supplies a cursor, bookmark, goal vectors, move
outcomes, termination and 16-action cap. Answer at the goal or abstain after
inspecting the indispensable missing edge. Both scripted search and the
fully authored reference also solved all fresh groups. Each fixed side
solved half the pairs and zero whole groups. No external store, teacher
inference, planning oracle, predictive loss or expression module ran during
scoring. This is supervised imitation with a constructed feature.

The [runner](../../experiments/comparison_features.py) trains on 1,536
episodes from seed 1201 using 384 Adam steps at 0.003 with batches of 64.
All nine fits and the authored control were fingerprinted before evaluation.
Each fit seed uses a fresh identity block at seed +100 and a goal reversal
block at seed +200. Direct, deep and return each have 32 graphs with mirrored
root edges. Transfer has 32 longer graphs with the goal switched between
the two leaves. Each graph contributes two complete/missing pairs. The
independent unit is a graph, giving 384 fresh graphs and 1,536 episodes per
arm over three blocks. A quartet requires both pairs entirely correct.

Require 90% pair and quartet success in every training and fresh stratum
and on transfer, 90% both complete transfer goals, a 20-point advantage over
the better fixed side on fresh return and transfer, and a 20-point drop on
return under reset. Prefer ordinary if it passes. Adopt aligned only with
a further 20-point advantage over both alternatives on direct pairs and
both complete transfer goals in every block. The [JSON report](comparison-features.json)
contains operations, errors, margins, fit histories and parameter counts.

**Limit.** Only root branches vary. Interior moves always use edge 0 and
the goal is an exact copy of a node vector. A controller can follow a fixed
search order and learn an equality test. Test the same frozen weights on a
changed stopping condition before claiming more flexible control.

- Status: `ok`
- Decision: `adopt_aligned_scaffolding` (`aligned_passes_and_improves_20pp_over_both`)
- Train seed: `1201` | Fit seeds: `[1801, 1802, 1803]`
- Evaluator step note: J263/J267 evaluators use archived J259 step; permitted because J272 parity with jepa_play.recurrent.step is verified.

| Seed | Arm | Train OK | Fresh OK | Transfer OK | Both-Complete | Transfer Pair | Reset Drop | Gate |
| ---: | --- | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| 1801 | `ordinary` | False | False | False | 0.000 | 0.000 | 0.359 | False |
| 1801 | `aligned` | True | True | True | 1.000 | 1.000 | 1.000 | True |
| 1801 | `scrambled` | False | False | False | 0.188 | 0.266 | 0.422 | False |
| 1802 | `ordinary` | False | False | False | 0.000 | 0.000 | 0.453 | False |
| 1802 | `aligned` | True | True | True | 1.000 | 1.000 | 1.000 | True |
| 1802 | `scrambled` | False | False | False | 0.000 | 0.000 | 0.469 | False |
| 1803 | `ordinary` | False | False | False | 0.000 | 0.000 | 0.484 | False |
| 1803 | `aligned` | True | True | True | 1.000 | 1.000 | 1.000 | True |
| 1803 | `scrambled` | False | False | False | 0.000 | 0.016 | 0.469 | False |

## Verification

A separate RTX 3090 training run reproduced all checkpoint fingerprints.
Epoch mean losses differed by at most 2.49 × 10⁻⁸. Both CPU reports matched
apart from those histories and all 39 decompressed logs were identical.
The training logs initially used literal backslash-n separators. The lead
normalized those separators in the replay copy, fixed the writer and added
a parsing regression test. RO02 replayed the recorded decisions independently
and matched outcomes, costs and grouped scores across 25,728 episodes and
183,640 operations. This includes controls, training and reset runs. Repeats
do not increase the number of independent test graphs.

All nine initialization fingerprints regenerated exactly on the RTX 3090.
CPU initialization differed by at most 2.981 × 10⁻⁸ per entry, enough to
change each fingerprint. Both devices preserved the matched initial entries
across arms. CPU evaluation loaded the saved GPU weights. We did not test
whether retraining on CPU reproduces the same behavior.

The [verification record](comparison-verification.json) includes the ten
checkpoint fingerprints and both run hashes. Trace hashes concatenate each
filename in sorted order, a zero byte and the decompressed bytes, using the
original separators before the log format correction.
